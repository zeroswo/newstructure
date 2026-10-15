// Included inside the CUDA implementation's anonymous namespace, after DeviceBuffer.
// Fit the decoded scalar coordinates using the existing fixed 5x5, sigma=1 px
// spatial weights. All neighbors come from the same immutable input map.
template<typename Fit, int CoefficientCount>
__global__ void absolutePolynomialKernel(
    const float* input, const std::uint8_t* valid, int width, int height, float* output)
{
    const std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= static_cast<std::size_t>(width) * height) return;
    const bool centerValid = valid[p] && isfinite(input[p]);
    const float center = centerValid ? input[p] : nanf("");
    // A missing center needs a finite reference from its first valid neighbor.
    // All samples in the fit use this same shift; never subtract NaN.
    double reference = centerValid ? static_cast<double>(center) : 0.0;
    bool haveReference = centerValid;
    const int x = static_cast<int>(p % width), y = static_cast<int>(p / width);
    Fit fit;
    for (int dy = -2; dy <= 2; ++dy)
        for (int dx = -2; dx <= 2; ++dx) {
            const int nx = x + dx, ny = y + dy;
            // Truncate the window: reflected samples would change its slope.
            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
            const std::size_t q = static_cast<std::size_t>(ny) * width + nx;
            if (!valid[q] || !isfinite(input[q])) continue;
            if (!haveReference) {
                reference = input[q];
                haveReference = true;
            }
            fit.add(dx, dy, static_cast<double>(input[q]) - reference, 0.0);
        }
    double coefficients[2][CoefficientCount]{}, rms[2]{};
    if (!fit.solve(coefficients, rms)) {
        output[p] = center;
        return;
    }
    // The local basis at (0,0) is [1,0,...,0]; undo the finite reference shift.
    const float fitted = static_cast<float>(reference + coefficients[0][0]);
    output[p] = isfinite(fitted) ? fitted : center;
}

struct AbsolutePhasePolynomialWorkspace
{
    DeviceBuffer<float> output;

    bool apply(float* coordinates, const std::uint8_t* valid, int width, int height,
               AbsolutePhaseFilterMethod method, cudaStream_t stream, std::string* error)
    {
        const std::size_t count = static_cast<std::size_t>(width) * height;
        if (output.count() < count && !output.allocate(count, error)) return false;
        const int blocks = static_cast<int>((count + kThreadCount - 1) / kThreadCount);
        if (method == AbsolutePhaseFilterMethod::Plane5x5) {
            absolutePolynomialKernel<weighted_plane::Fit, 3><<<blocks, kThreadCount, 0, stream>>>(
                coordinates, valid, width, height, output.data());
        } else if (method == AbsolutePhaseFilterMethod::Quadratic5x5) {
            absolutePolynomialKernel<weighted_quadratic::Fit, 6><<<blocks, kThreadCount, 0, stream>>>(
                coordinates, valid, width, height, output.data());
        } else {
            setError(error, "Unsupported absolute-phase polynomial method.");
            return false;
        }
        if (!checkCuda(cudaGetLastError(), "absolute-phase 5x5 polynomial fit", error)) return false;
        return checkCuda(cudaMemcpyAsync(coordinates, output.data(), count * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream),
                         "copy absolute-phase polynomial output", error);
    }
};

// Included inside the CUDA implementation's anonymous namespace, after DeviceBuffer.
// Scalar Gaussian convolution of decoded projector coordinates. Scaling by 2*pi/L
// commutes with this filter, so the diagnostic absolute phase uses the same result.
// Reflect-101 image borders; normalize over the original finite valid samples,
// including at invalid centers so neighborhood support can fill holes.
__device__ int absoluteGaussianReflect(int coordinate, int length)
{
    if (length == 1) return 0;
    const int period = 2 * (length - 1);
    coordinate %= period;
    if (coordinate < 0) coordinate += period;
    return coordinate < length ? coordinate : period - coordinate;
}

__global__ void absoluteGaussianHorizontalKernel(
    const float* coordinates, const std::uint8_t* valid, int width, int height,
    int radius, float inverseTwoSigmaSquared, float2* statistics)
{
    const std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= static_cast<std::size_t>(width) * height) return;
    const int x = static_cast<int>(p % width), y = static_cast<int>(p / width);
    float sum = 0.0F, weights = 0.0F;
    // Even an invalid center needs statistics: vertical convolution can use
    // its valid horizontal neighbors. Do not normalize between the two passes.
    for (int dx = -radius; dx <= radius; ++dx) {
        const std::size_t q = static_cast<std::size_t>(y) * width
            + absoluteGaussianReflect(x + dx, width);
        const float value = coordinates[q];
        if (!valid[q] || !isfinite(value)) continue;
        const float weight = expf(-static_cast<float>(dx * dx) * inverseTwoSigmaSquared);
        sum += weight * value;
        weights += weight;
    }
    statistics[p] = make_float2(sum, weights);
}

__global__ void absoluteGaussianVerticalKernel(
    const float2* statistics, const std::uint8_t* valid, int width, int height,
    int radius, float inverseTwoSigmaSquared, bool fillOnly, float* coordinates)
{
    const std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= static_cast<std::size_t>(width) * height) return;
    const float center = valid[p] && isfinite(coordinates[p]) ? coordinates[p] : nanf("");
    if (fillOnly && isfinite(center)) return;
    const int x = static_cast<int>(p % width), y = static_cast<int>(p / width);
    float sum = 0.0F, weights = 0.0F;
    for (int dy = -radius; dy <= radius; ++dy) {
        const std::size_t q = static_cast<std::size_t>(absoluteGaussianReflect(y + dy, height))
            * width + x;
        const float2 horizontal = statistics[q];
        const float weight = expf(-static_cast<float>(dy * dy) * inverseTwoSigmaSquared);
        sum += weight * horizontal.x;
        weights += weight * horizontal.y;
    }
    const float filtered = weights > 0.0F ? sum / weights : center;
    // This pass only reads the original coordinate at its own pixel; neighboring
    // inputs are entirely in statistics, so writing coordinates in place is safe.
    coordinates[p] = isfinite(filtered) ? filtered : center;
}

struct AbsolutePhaseGaussianWorkspace
{
    DeviceBuffer<float2> horizontal;

    bool apply(float* coordinates, const std::uint8_t* valid, int width, int height,
               double sigma, cudaStream_t stream, std::string* error, bool fillOnly = false)
    {
        const std::size_t count = static_cast<std::size_t>(width) * height;
        if (horizontal.count() < count && !horizontal.allocate(count, error)) return false;
        const int radius = static_cast<int>(std::ceil(3.0 * sigma));
        const float inverseTwoSigmaSquared = static_cast<float>(1.0 / (2.0 * sigma * sigma));
        const int blocks = static_cast<int>((count + kThreadCount - 1) / kThreadCount);
        absoluteGaussianHorizontalKernel<<<blocks, kThreadCount, 0, stream>>>(
            coordinates, valid, width, height, radius, inverseTwoSigmaSquared, horizontal.data());
        if (!checkCuda(cudaGetLastError(), "absolute-phase Gaussian horizontal pass", error)) return false;
        absoluteGaussianVerticalKernel<<<blocks, kThreadCount, 0, stream>>>(
            horizontal.data(), valid, width, height, radius, inverseTwoSigmaSquared, fillOnly, coordinates);
        return checkCuda(cudaGetLastError(), "absolute-phase Gaussian vertical pass", error);
    }
};

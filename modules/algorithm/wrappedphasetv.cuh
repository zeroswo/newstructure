// Included in the CUDA implementation's anonymous namespace after DeviceBuffer.
// Vectorial isotropic TV: min_U 0.5||U-f||^2 + lambda sum ||D U||_2.
// U=(C,S), D U=(DxC,DyC,DxS,DyS); each frequency has its own dual field.
// Forward differences and div=-D^T use zero outward flux (Neumann boundary).

__global__ void tvInitializeKernel(const float2* components, std::size_t count,
                                    bool normalized, float2* input, float2* current,
                                    float2* extrapolated, float4* dual)
{
    const std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= count) return;
    float2 value = components[p];
    const float radius = hypotf(value.x, value.y);
    if (!isfinite(value.x) || !isfinite(value.y) || !isfinite(radius))
        value = make_float2(0.0F, 0.0F);
    else if (normalized)
        value = radius > 1.0e-12F ? make_float2(value.x / radius, value.y / radius)
                                    : make_float2(0.0F, 0.0F);
    input[p] = current[p] = extrapolated[p] = value;
    dual[p] = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
}

__global__ void tvDualKernel(const float2* extrapolated, float4* dual,
                             int width, int height, float step, float strength)
{
    const std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t count = static_cast<std::size_t>(width) * height;
    if (p >= count) return;
    const int x = static_cast<int>(p % width), y = static_cast<int>(p / width);
    const float2 center = extrapolated[p];
    const float2 right = x + 1 < width ? extrapolated[p + 1] : center;
    const float2 down = y + 1 < height ? extrapolated[p + width] : center;
    float4 q = dual[p];
    q.x = x + 1 < width ? q.x + step * (right.x - center.x) : 0.0F;
    q.y = y + 1 < height ? q.y + step * (down.x - center.x) : 0.0F;
    q.z = x + 1 < width ? q.z + step * (right.y - center.y) : 0.0F;
    q.w = y + 1 < height ? q.w + step * (down.y - center.y) : 0.0F;
    const float norm = hypotf(hypotf(q.x, q.y), hypotf(q.z, q.w));
    if (norm > strength) {
        const float scale = strength / norm;
        q.x *= scale; q.y *= scale; q.z *= scale; q.w *= scale;
    }
    // Only this thread reads/writes dual[p]; neighbor dual values are read by
    // the subsequent kernel, once this entire launch has completed.
    dual[p] = q;
}

__global__ void tvPrimalKernel(const float2* input, const float4* dual,
                               int width, int height, float step,
                               float2* current, float2* extrapolated)
{
    const std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t count = static_cast<std::size_t>(width) * height;
    if (p >= count) return;
    const int x = static_cast<int>(p % width), y = static_cast<int>(p / width);
    const float4 center = dual[p];
    const float4 left = x > 0 ? dual[p - 1] : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    const float4 up = y > 0 ? dual[p - width] : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    const float divC = center.x - left.x + center.y - up.y;
    const float divS = center.z - left.z + center.w - up.w;
    const float2 old = current[p], original = input[p];
    const float reciprocal = 1.0F / (1.0F + step);
    const float2 next = make_float2((old.x + step * (divC + original.x)) * reciprocal,
                                   (old.y + step * (divS + original.y)) * reciprocal);
    current[p] = next;
    // theta=1; keep Ubar separate because the next dual launch reads neighbors.
    extrapolated[p] = make_float2(2.0F * next.x - old.x, 2.0F * next.y - old.y);
}

__global__ void tvRecoverKernel(const float2* filtered, std::size_t count,
                                bool normalized, float2* components)
{
    const std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= count) return;
    const float2 original = components[p], result = filtered[p];
    const float radius = hypotf(original.x, original.y);
    // Keep the post-SWT input on degeneration; never turn a zero/nonfinite
    // input pair into a fabricated phase. No pixel is rejected here.
    if (!isfinite(radius) || radius <= 1.0e-12F
        || !isfinite(result.x) || !isfinite(result.y)
        || hypotf(result.x, result.y) <= 1.0e-12F) return;
    const float scale = normalized ? radius : 1.0F;
    components[p] = make_float2(result.x * scale, result.y * scale);
}

class TvWorkspace
{
public:
    bool filter(float2* components, int width, int height,
                const PhaseEnhancementOptions& options,
                cudaStream_t stream, std::string* error)
    {
        if (!validatePhaseEnhancement(options, error)) return false;
        if (!hasActiveTv(options)) return true;
        if (!components || width <= 0 || height <= 0) {
            setError(error, "Invalid TV components or image dimensions.");
            return false;
        }
        const std::size_t count = static_cast<std::size_t>(width) * height;
        if (count == 1) return true;
        if (count > static_cast<std::size_t>(INT_MAX)) {
            setError(error, "TV image exceeds the supported pixel count.");
            return false;
        }
        if (!ensureCapacity(input_, count, error) || !ensureCapacity(current_, count, error)
            || !ensureCapacity(extrapolated_, count, error) || !ensureCapacity(dual_, count, error)) return false;
        const int blocks = static_cast<int>((count + kThreadCount - 1) / kThreadCount);
        const bool normalized = options.tvInputSource == TvInputSource::NormalizedComponents;
        const float step = static_cast<float>(options.tvStep);
        const float strength = static_cast<float>(options.tvStrength);
        tvInitializeKernel<<<blocks, kThreadCount, 0, stream>>>(components, count, normalized,
            input_.data(), current_.data(), extrapolated_.data(), dual_.data());
        if (!checkCuda(cudaGetLastError(), "TV initialize C/S and dual field", error)) return false;
        for (int iteration = 0; iteration < options.tvIterations; ++iteration) {
            tvDualKernel<<<blocks, kThreadCount, 0, stream>>>(extrapolated_.data(), dual_.data(),
                width, height, step, strength);
            if (!checkCuda(cudaGetLastError(), "TV PDHG dual update", error)) return false;
            tvPrimalKernel<<<blocks, kThreadCount, 0, stream>>>(input_.data(), dual_.data(),
                width, height, step, current_.data(), extrapolated_.data());
            if (!checkCuda(cudaGetLastError(), "TV PDHG primal update", error)) return false;
        }
        tvRecoverKernel<<<blocks, kThreadCount, 0, stream>>>(current_.data(), count,
            normalized, components);
        return checkCuda(cudaGetLastError(), "TV recover amplitude-bearing C/S", error);
    }

private:
    template<typename T>
    static bool ensureCapacity(DeviceBuffer<T>& buffer, std::size_t count, std::string* error)
    {
        return buffer.count() >= count || buffer.allocate(count, error);
    }
    DeviceBuffer<float2> input_, current_, extrapolated_;
    DeviceBuffer<float4> dual_;
};

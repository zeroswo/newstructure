// Common floating C+iS adapters and GPU MAD for complex BM3D/WFF.
// Included after DeviceBuffer, inside the CUDA implementation's anonymous namespace.
__device__ float2 csAdd(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }
__device__ float2 csScale(float2 a, float s) { return make_float2(a.x * s, a.y * s); }
__device__ int csReflect(int x, int n) {
    if (n <= 1) return 0;
    const int period = 2 * (n - 1); x %= period;
    if (x < 0) x += period;
    return x < n ? x : period - x;
}
template<typename T> bool csEnsure(DeviceBuffer<T>& buffer, std::size_t n, std::string* error) {
    return buffer.count() >= n || buffer.allocate(n, error);
}
__global__ void csPrepareKernel(const float2* source, std::size_t count, bool normalized, float2* input) {
    const std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= count) return;
    float2 v = source[p]; const float r = hypotf(v.x, v.y);
    if (!isfinite(r)) v = make_float2(0, 0);
    else if (normalized) v = r > 1.0e-12F ? csScale(v, 1.0F / r) : make_float2(0, 0);
    input[p] = v;
}
__global__ void csRecoverKernel(const float2* filtered, std::size_t count, bool normalized, float2* source) {
    const std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= count) return;
    const float2 v = filtered[p]; const float originalRadius = hypotf(source[p].x, source[p].y);
    const float resultRadius = hypotf(v.x, v.y);
    if (!isfinite(originalRadius) || originalRadius <= 1.0e-12F || !isfinite(resultRadius) || resultRadius <= 1.0e-12F) return;
    const float2 result = csScale(v, normalized ? originalRadius : 1.0F);
    if (isfinite(result.x) && isfinite(result.y)) source[p] = result;
}
__global__ void csFixedNoiseKernel(float sigma, float* result) { *result = sigma; }
__global__ void csNoiseSamplesKernel(const float2* input, int width, int height,
                                     int columns, int rows, int channel, float* samples) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= columns * rows) return;
    const int gx = p % columns, gy = p / columns;
    const int x0 = gx * (width - 2) / columns, x1 = (gx + 1) * (width - 2) / columns;
    const int y0 = gy * (height - 2) / rows, y1 = (gy + 1) * (height - 2) / rows;
    unsigned h = static_cast<unsigned>(p) * 747796405U + 2891336453U;
    h = ((h >> ((h >> 28U) + 4U)) ^ h) * 277803737U; h = (h >> 22U) ^ h;
    const int x = 1 + x0 + static_cast<int>(h % (x1 - x0));
    const int y = 1 + y0 + static_cast<int>((h >> 12U) % (y1 - y0));
    float value = 0;
    for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
        const float2 v = input[(y + dy) * width + x + dx];
        value += (dy == 0 ? -2.0F : 1.0F) * (dx == 0 ? -2.0F : 1.0F) * (channel ? v.y : v.x);
    }
    samples[p] = value;
}
__global__ void csNoiseMedianKernel(const float* sorted, int count, float* median) {
    *median = count % 2 ? sorted[count / 2] : 0.5F * (sorted[count / 2 - 1] + sorted[count / 2]);
}
__global__ void csNoiseDeviationsKernel(float* samples, int count, const float* median) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < count) samples[p] = fabsf(samples[p] - *median);
}
__global__ void csNoiseCombineKernel(const float* statistics, float floor, float* sigma) {
    *sigma = fmaxf(floor, hypotf(statistics[2], statistics[3]) / (6.0F * 0.6744897502F * 1.4142135624F));
}
class CsNoiseWorkspace {
public:
    bool resolve(const float2* input, int width, int height, bool automatic, double sigma,
                 double floor, cudaStream_t stream, std::string* error) {
        if (!csEnsure(sigma_, 1, error)) return false;
        if (!automatic || width < 3 || height < 3) {
            csFixedNoiseKernel<<<1, 1, 0, stream>>>(static_cast<float>(automatic ? floor : sigma), sigma_.data());
            return checkCuda(cudaGetLastError(), "complex noise sigma", error);
        }
        const int w = width - 2, h = height - 2;
        const int columns = std::min(w, std::max(1, std::min(4096, static_cast<int>(std::sqrt(4096.0 * w / h)))));
        const int rows = std::min(h, 4096 / columns), count = columns * rows;
        if (!csEnsure(samples_, count, error) || !csEnsure(sorted_, count, error) || !csEnsure(stats_, 4, error)) return false;
        if (sortCount_ != count) {
            if (!checkCuda(cub::DeviceRadixSort::SortKeys(nullptr, temporaryBytes_, samples_.data(), sorted_.data(),
                    count, 0, 32, stream), "complex MAD workspace query", error)
                || !csEnsure(temporary_, temporaryBytes_, error)) return false;
            sortCount_ = count;
        }
        const int blocks = (count + kThreadCount - 1) / kThreadCount;
        for (int channel = 0; channel < 2; ++channel) {
            csNoiseSamplesKernel<<<blocks, kThreadCount, 0, stream>>>(input, width, height, columns, rows, channel, samples_.data());
            if (!median(count, stats_.data() + channel, stream, error)) return false;
            csNoiseDeviationsKernel<<<blocks, kThreadCount, 0, stream>>>(samples_.data(), count, stats_.data() + channel);
            if (!median(count, stats_.data() + 2 + channel, stream, error)) return false;
        }
        csNoiseCombineKernel<<<1, 1, 0, stream>>>(stats_.data(), static_cast<float>(floor), sigma_.data());
        return checkCuda(cudaGetLastError(), "complex HH MAD noise estimate", error);
    }
    const float* data() const { return sigma_.data(); }
private:
    bool median(int count, float* result, cudaStream_t stream, std::string* error) {
        if (!checkCuda(cub::DeviceRadixSort::SortKeys(temporary_.data(), temporaryBytes_, samples_.data(), sorted_.data(),
                count, 0, 32, stream), "complex MAD sort", error)) return false;
        csNoiseMedianKernel<<<1, 1, 0, stream>>>(sorted_.data(), count, result);
        return checkCuda(cudaGetLastError(), "complex MAD median", error);
    }
    int sortCount_ = 0; std::size_t temporaryBytes_ = 0;
    DeviceBuffer<float> samples_, sorted_, stats_, sigma_;
    DeviceBuffer<std::uint8_t> temporary_;
};

// Complex local STFT filtering, adapted from denoise/WFF. C2C retains both C/S.
struct CsWffBands { int count; bool restricted, preserveDc; float bounds[8][4]; };
__global__ void csWffWindowKernel(float* window, int kw, int kh, float sx, float sy, float normalization) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= kw * kh) return;
    const float x = (p % kw - kw / 2) / sx, y = (p / kw - kh / 2) / sy;
    window[p] = expf(-0.5F * (x * x + y * y)) * normalization;
}
__global__ void csWffPackKernel(const float2* input, int width, int height, const float* window,
    int kw, int kh, int hop, int columns, std::size_t first, std::size_t total, int fftSize,
    bool removeMean, float inverseWindowSum, float2* means, cufftComplex* spectra) {
    const int t = threadIdx.x, batch = blockIdx.x, fftPixels = fftSize * fftSize;
    const std::size_t id = first + batch, base = static_cast<std::size_t>(batch) * fftPixels;
    if (id >= total) {
        for (int k = t; k < fftPixels; k += blockDim.x) spectra[base + k] = make_float2(0, 0);
        if (t == 0) means[batch] = make_float2(0, 0);
        return;
    }
    const int cx = static_cast<int>(id % columns) * hop, cy = static_cast<int>(id / columns) * hop;
    __shared__ float2 sums[256];
    float2 sum = make_float2(0, 0);
    if (removeMean) for (int p = t; p < kw * kh; p += blockDim.x) {
        const int x = csReflect(cx + p % kw - kw / 2, width), y = csReflect(cy + p / kw - kh / 2, height);
        sum = csAdd(sum, csScale(input[static_cast<std::size_t>(y) * width + x], window[p]));
    }
    sums[t] = sum; __syncthreads();
    for (int stride = 128; stride; stride /= 2) {
        if (t < stride) sums[t] = csAdd(sums[t], sums[t + stride]);
        __syncthreads();
    }
    const float2 mean = csScale(sums[0], inverseWindowSum);
    if (t == 0) means[batch] = mean;
    for (int k = t; k < fftPixels; k += blockDim.x) {
        const int px = k % fftSize, py = k / fftSize;
        float2 value = make_float2(0, 0);
        if (px < kw && py < kh) {
            const int x = csReflect(cx + px - kw / 2, width), y = csReflect(cy + py - kh / 2, height);
            const float2 v = input[static_cast<std::size_t>(y) * width + x];
            value = make_float2((v.x - mean.x) * window[py * kw + px], (v.y - mean.y) * window[py * kw + px]);
        }
        spectra[base + k] = value;
    }
}
__global__ void csWffThresholdKernel(cufftComplex* spectra, std::size_t count, int fftSize,
                                     const float* sigma, float factor, CsWffBands bands) {
    const std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= count) return;
    const int k = static_cast<int>(p % (fftSize * fftSize)), x = k % fftSize, y = k / fftSize;
    const float omegaX = 6.28318530718F * (x < (fftSize + 1) / 2 ? x : x - fftSize) / fftSize;
    const float omegaY = 6.28318530718F * (y < (fftSize + 1) / 2 ? y : y - fftSize) / fftSize;
    bool keep = !bands.restricted;
    for (int b = 0; b < bands.count && !keep; ++b)
        keep = omegaX >= bands.bounds[b][0] && omegaX <= bands.bounds[b][1]
            && omegaY >= bands.bounds[b][2] && omegaY <= bands.bounds[b][3];
    const float2 v = spectra[p];
    keep = keep && hypotf(v.x, v.y) >= factor * 1.4142135624F * *sigma;
    if (k == 0 && bands.preserveDc) keep = true;
    if (!keep) spectra[p] = make_float2(0, 0);
}
__global__ void csWffAggregateKernel(const cufftComplex* spectra, const float2* means, const float* window,
    int width, int height, int kw, int kh, int hop, int columns, std::size_t first, std::size_t total,
    int fftSize, float2* numerator, float* denominator) {
    const std::size_t id = first + blockIdx.x;
    if (id >= total) return;
    const int cx = static_cast<int>(id % columns) * hop, cy = static_cast<int>(id / columns) * hop;
    const float inverse = 1.0F / (fftSize * fftSize); const float2 mean = means[blockIdx.x];
    const std::size_t base = static_cast<std::size_t>(blockIdx.x) * fftSize * fftSize;
    for (int k = threadIdx.x; k < kw * kh; k += blockDim.x) {
        const int px = k % kw, py = k / kw, x = cx + px - kw / 2, y = cy + py - kh / 2;
        if (x < 0 || x >= width || y < 0 || y >= height) continue;
        const float w = window[k], weight = w * w; const float2 v = spectra[base + py * fftSize + px];
        const std::size_t p = static_cast<std::size_t>(y) * width + x;
        atomicAdd(&numerator[p].x, inverse * v.x * w + mean.x * weight);
        atomicAdd(&numerator[p].y, inverse * v.y * w + mean.y * weight);
        atomicAdd(denominator + p, weight);
    }
}
__global__ void csNormalizeAccumKernel(float2* numerator, const float* denominator,
                                       const float2* input, std::size_t count) {
    const std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p < count) numerator[p] = denominator[p] > 0 ? csScale(numerator[p], 1.0F / denominator[p]) : input[p];
}
class ComplexWffWorkspace {
public:
    ~ComplexWffWorkspace() { if (plan_) cufftDestroy(plan_); }
    bool filter(float2* components, int width, int height, const PhaseEnhancementOptions& options,
                cudaStream_t stream, std::string* error) {
        if (!validatePhaseEnhancement(options, error)) return false;
        if (!hasActiveWff(options)) return true;
        if (!components || width <= 0 || height <= 0) { setError(error, "Invalid WFF input dimensions."); return false; }
        const auto& w = options.wff;
        const std::size_t pixels = static_cast<std::size_t>(width) * height;
        if (pixels == 1) return true;
        if (pixels > INT_MAX) { setError(error, "WFF image is too large."); return false; }
        const int kw = 2 * static_cast<int>(std::ceil(w.sigmaX * w.truncate)) + 1;
        const int kh = 2 * static_cast<int>(std::ceil(w.sigmaY * w.truncate)) + 1;
        const int columns = (width - 1 + w.windowStep - 1) / w.windowStep + 1;
        const int rows = (height - 1 + w.windowStep - 1) / w.windowStep + 1;
        const std::size_t total = static_cast<std::size_t>(columns) * rows;
        const int batch = static_cast<int>(std::min<std::size_t>(w.batchWindows, total));
        const std::size_t fftCount = static_cast<std::size_t>(batch) * w.fftSize * w.fftSize;
        if (!csEnsure(input_, pixels, error) || !csEnsure(numerator_, pixels, error) || !csEnsure(denominator_, pixels, error)
            || !csEnsure(window_, kw * kh, error) || !csEnsure(means_, batch, error) || !csEnsure(spectra_, fftCount, error)) return false;
        if (!plan_ || fftSize_ != w.fftSize || batch_ != batch) {
            if (plan_) { cufftDestroy(plan_); plan_ = 0; }
            int n[2]{w.fftSize, w.fftSize};
            if (!fftCheck(cufftPlanMany(&plan_, 2, n, nullptr, 1, w.fftSize * w.fftSize,
                    nullptr, 1, w.fftSize * w.fftSize, CUFFT_C2C, batch), "plan", error)) return false;
            fftSize_ = w.fftSize; batch_ = batch;
        }
        if (!fftCheck(cufftSetStream(plan_, stream), "stream", error)) return false;
        double normX = 0, normY = 0, sumX = 0, sumY = 0;
        for (int i = -kw / 2; i <= kw / 2; ++i) { const double v = std::exp(-0.5 * i * i / (w.sigmaX * w.sigmaX)); normX += v * v; sumX += v; }
        for (int i = -kh / 2; i <= kh / 2; ++i) { const double v = std::exp(-0.5 * i * i / (w.sigmaY * w.sigmaY)); normY += v * v; sumY += v; }
        const float normalization = static_cast<float>(1.0 / std::sqrt(normX * normY));
        const float inverseSum = static_cast<float>(1.0 / (sumX * sumY * normalization));
        csWffWindowKernel<<<(kw * kh + 255) / 256, 256, 0, stream>>>(window_.data(), kw, kh,
            static_cast<float>(w.sigmaX), static_cast<float>(w.sigmaY), normalization);
        const int blocks = static_cast<int>((pixels + 255) / 256);
        const bool normalized = w.inputSource == ComplexInputSource::NormalizedComponents;
        csPrepareKernel<<<blocks, 256, 0, stream>>>(components, pixels, normalized, input_.data());
        if (!noise_.resolve(input_.data(), width, height, w.automaticNoise, w.noiseSigma, w.noiseFloor, stream, error)
            || !checkCuda(cudaMemsetAsync(numerator_.data(), 0, pixels * sizeof(float2), stream), "WFF clear numerator", error)
            || !checkCuda(cudaMemsetAsync(denominator_.data(), 0, pixels * sizeof(float), stream), "WFF clear denominator", error)) return false;
        CsWffBands bands{}; bands.restricted = w.restrictFrequencies; bands.preserveDc = w.preserveDc;
        bands.count = w.restrictFrequencies ? static_cast<int>(w.bands.size()) : 0;
        for (int b = 0; b < bands.count; ++b) {
            bands.bounds[b][0] = static_cast<float>(w.bands[b].xMin); bands.bounds[b][1] = static_cast<float>(w.bands[b].xMax);
            bands.bounds[b][2] = static_cast<float>(w.bands[b].yMin); bands.bounds[b][3] = static_cast<float>(w.bands[b].yMax);
        }
        for (std::size_t first = 0; first < total; first += batch) {
            csWffPackKernel<<<batch, 256, 0, stream>>>(input_.data(), width, height, window_.data(), kw, kh,
                w.windowStep, columns, first, total, w.fftSize, w.removeLocalMean, inverseSum, means_.data(), spectra_.data());
            if (!fftCheck(cufftExecC2C(plan_, spectra_.data(), spectra_.data(), CUFFT_FORWARD), "forward", error)) return false;
            csWffThresholdKernel<<<static_cast<unsigned>((fftCount + 255) / 256), 256, 0, stream>>>(spectra_.data(), fftCount,
                w.fftSize, noise_.data(), static_cast<float>(w.thresholdFactor), bands);
            if (!fftCheck(cufftExecC2C(plan_, spectra_.data(), spectra_.data(), CUFFT_INVERSE), "inverse", error)) return false;
            csWffAggregateKernel<<<batch, 256, 0, stream>>>(spectra_.data(), means_.data(), window_.data(), width, height,
                kw, kh, w.windowStep, columns, first, total, w.fftSize, numerator_.data(), denominator_.data());
            if (!checkCuda(cudaGetLastError(), "WFF batch filtering", error)) return false;
        }
        csNormalizeAccumKernel<<<blocks, 256, 0, stream>>>(numerator_.data(), denominator_.data(), input_.data(), pixels);
        csRecoverKernel<<<blocks, 256, 0, stream>>>(numerator_.data(), pixels, normalized, components);
        return checkCuda(cudaGetLastError(), "WFF C/S recovery", error);
    }
private:
    static bool fftCheck(cufftResult status, const char* operation, std::string* error) {
        if (status == CUFFT_SUCCESS) return true;
        setError(error, std::string("complex WFF cuFFT ") + operation + " failed: " + std::to_string(static_cast<int>(status))); return false;
    }
    cufftHandle plan_ = 0; int fftSize_ = 0, batch_ = 0;
    DeviceBuffer<float2> input_, numerator_, means_;
    DeviceBuffer<float> denominator_, window_;
    DeviceBuffer<cufftComplex> spectra_;
    CsNoiseWorkspace noise_;
};

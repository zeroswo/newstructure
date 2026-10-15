// Two-stage complex DCT-BM3D, extending denoise/BM3D and the existing CUDA
// scalar BM3D. Matching, threshold support, Wiener gains and aggregation are
// shared by C/S. This is not the adaptive HOSVD CD-BM3D variant.
__device__ float csBesselI0(float x) {
    float term = 1, sum = 1;
    for (int k = 1; k < 32; ++k) { term *= x * x / (4.0F * k * k); sum += term; }
    return sum;
}
__global__ void csBm3dMatricesKernel(float* spatial, float* group, float* window, float beta) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < 80) {
        const int n = p < 16 ? 4 : 8, q = p < 16 ? p : p - 16, k = q / n, x = q % n;
        spatial[p] = sqrtf((k ? 2.0F : 1.0F) / n) * cosf(3.141592653589793F * (x + 0.5F) * k / n);
        const float a = 2.0F * k / (n - 1) - 1, b = 2.0F * x / (n - 1) - 1;
        const float maximumPosition = 1.0F / (n - 1);
        const float peak = csBesselI0(beta * sqrtf(1.0F - maximumPosition * maximumPosition));
        window[p] = csBesselI0(beta * sqrtf(fmaxf(0, 1 - a * a)))
            * csBesselI0(beta * sqrtf(fmaxf(0, 1 - b * b))) / (peak * peak);
    }
    for (int n = 1; n <= 32; n *= 2) {
        const int offset = (n * n - 1) / 3;
        if (p >= offset && p < offset + n * n) {
            const int q = p - offset, k = q / n, x = q % n;
            group[p] = sqrtf((k ? 2.0F : 1.0F) / n) * cosf(3.141592653589793F * (x + 0.5F) * k / n);
        }
    }
}
__device__ int csBm3dAnchor(int index, int length, int size, int step) { return min(index * step, length - size); }
__global__ void csBm3dFeaturesKernel(const float2* input, int width, int height, int size,
                                     const float* matrix, float2* features) {
    const int anchor = blockIdx.x, t = threadIdx.x, columns = width - size + 1;
    const int x = anchor % columns, y = anchor / columns, count = size * size, base = size == 4 ? 0 : 16;
    __shared__ float2 pixels[64], rows[64];
    pixels[t] = t < count ? input[(y + t / size) * width + x + t % size] : make_float2(0, 0);
    __syncthreads();
    float2 value = make_float2(0, 0);
    if (t < count) for (int px = 0; px < size; ++px)
        value = csAdd(value, csScale(pixels[t / size * size + px], matrix[base + t % size * size + px]));
    rows[t] = value; __syncthreads();
    value = make_float2(0, 0);
    if (t < count) {
        for (int py = 0; py < size; ++py)
            value = csAdd(value, csScale(rows[py * size + t % size], matrix[base + t / size * size + py]));
        features[static_cast<std::size_t>(anchor) * count + t] = value;
    }
}
// One warp per reference block; all candidate positions are backed by a dense
// bounded-tile feature cache, so reference/search steps remain independent.
__global__ void csBm3dMatchKernel(const float2* features, int width, int height, int size,
    int referenceStep, int searchStep, int referenceColumns, int referenceCount, int radius,
    int maximumGroup, const float* sigma, float limitFactor, float prefilterFactor,
    int* groups, std::uint8_t* groupSizes) {
    const int lane = threadIdx.x % 32, ref = blockIdx.x * 4 + threadIdx.x / 32;
    if (ref >= referenceCount) return;
    const int x = csBm3dAnchor(ref % referenceColumns, width, size, referenceStep);
    const int y = csBm3dAnchor(ref / referenceColumns, height, size, referenceStep);
    const int columns = width - size + 1, self = y * columns + x, count = size * size;
    const float variance = 2.0F * *sigma * *sigma, limit = limitFactor * variance;
    const float prefilter = prefilterFactor * 1.4142135624F * *sigma;
    int ids[32], used = 1; float distances[32];
    if (lane == 0) { ids[0] = self; distances[0] = 0; }
    const int x0 = max(0, x - radius), y0 = max(0, y - radius);
    const int x1 = min(width - size, x + radius), y1 = min(height - size, y + radius);
    for (int by = y0; by <= y1; by += searchStep) for (int bx = x0; bx <= x1; bx += searchStep) {
        const int other = by * columns + bx;
        if (other == self) continue;
        float distance = 0;
        for (int k = lane; k < count; k += 32) {
            float2 a = features[static_cast<std::size_t>(self) * count + k];
            float2 b = features[static_cast<std::size_t>(other) * count + k];
            if (hypotf(a.x, a.y) < prefilter) a = make_float2(0, 0);
            if (hypotf(b.x, b.y) < prefilter) b = make_float2(0, 0);
            distance += (a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y);
        }
        for (int shift = 16; shift; shift /= 2) distance += __shfl_down_sync(0xffffffffU, distance, shift);
        if (lane == 0) {
            distance /= count;
            if (distance <= limit) {
                int at = used;
                while (at > 1 && (distance < distances[at - 1] || (distance == distances[at - 1] && other < ids[at - 1]))) --at;
                if (at < maximumGroup) {
                    for (int j = min(used, maximumGroup - 1); j > at; --j) { ids[j] = ids[j - 1]; distances[j] = distances[j - 1]; }
                    ids[at] = other; distances[at] = distance; used = min(used + 1, maximumGroup);
                }
            }
        }
    }
    if (lane == 0) {
        int n = 1; while (n * 2 <= used) n *= 2;
        groupSizes[ref] = static_cast<std::uint8_t>(n);
        for (int j = 0; j < n; ++j) groups[static_cast<std::size_t>(ref) * 32 + j] = ids[j];
    }
}
template<bool Wiener>
__global__ void csBm3dCollaborativeKernel(const float2* noisy, const float2* basic,
    const int* groups, const std::uint8_t* sizes, int width, int size, const float* sigma,
    float hardMultiplier, const float* spatial, const float* group, const float* window,
    float2* numerator, float* denominator) {
    const int ref = blockIdx.x, t = threadIdx.x, n = sizes[ref], count = size * size;
    const int base = size == 4 ? 0 : 16, groupBase = (n * n - 1) / 3, columns = width - size + 1;
    __shared__ float2 spectrum[32 * 64], scratch[32 * 64];
    __shared__ float reliability[64];
    const float variance = fmaxf(2.0F * *sigma * *sigma, 1.0e-20F);
    const float threshold = hardMultiplier * 1.4142135624F * *sigma;
    float energy = 0;
    for (int k = 0; k < n; ++k) {
        float2 coefficient = make_float2(0, 0), pilot = make_float2(0, 0);
        if (t < count) for (int j = 0; j < n; ++j) {
            const int other = groups[static_cast<std::size_t>(ref) * 32 + j];
            const float a = group[groupBase + k * n + j];
            coefficient = csAdd(coefficient, csScale(noisy[static_cast<std::size_t>(other) * count + t], a));
            if constexpr (Wiener) pilot = csAdd(pilot, csScale(basic[static_cast<std::size_t>(other) * count + t], a));
        }
        float gain = 0;
        if (t < count) {
            if constexpr (Wiener) {
                const float power = pilot.x * pilot.x + pilot.y * pilot.y;
                gain = t == 0 && k == 0 ? 1.0F : power / (power + variance);
            } else gain = (t == 0 && k == 0) || hypotf(coefficient.x, coefficient.y) >= threshold ? 1.0F : 0.0F;
        }
        spectrum[k * 64 + t] = csScale(coefficient, gain);
        energy += Wiener ? gain * gain : gain;
    }
    reliability[t] = energy; __syncthreads();
    for (int stride = 32; stride; stride /= 2) { if (t < stride) reliability[t] += reliability[t + stride]; __syncthreads(); }
    const float groupWeight = reliability[0] > 0 ? 1.0F / reliability[0] : 1;
    for (int j = 0; j < n; ++j) {
        float2 value = make_float2(0, 0);
        for (int k = 0; k < n; ++k) value = csAdd(value, csScale(spectrum[k * 64 + t], group[groupBase + k * n + j]));
        scratch[j * 64 + t] = value;
    }
    __syncthreads();
    // Reuse spectrum as inverse-spatial intermediate to stay below 48 KiB.
    for (int j = 0; j < n; ++j) {
        float2 value = make_float2(0, 0);
        if (t < count) for (int kx = 0; kx < size; ++kx)
            value = csAdd(value, csScale(scratch[j * 64 + t / size * size + kx], spatial[base + kx * size + t % size]));
        spectrum[j * 64 + t] = value;
    }
    __syncthreads();
    if (t < count) {
        const float weight = groupWeight * window[base + t];
        for (int j = 0; j < n; ++j) {
            float2 value = make_float2(0, 0);
            for (int ky = 0; ky < size; ++ky)
                value = csAdd(value, csScale(spectrum[j * 64 + ky * size + t % size], spatial[base + ky * size + t / size]));
            const int other = groups[static_cast<std::size_t>(ref) * 32 + j];
            const int p = (other / columns + t / size) * width + other % columns + t % size;
            atomicAdd(&numerator[p].x, weight * value.x); atomicAdd(&numerator[p].y, weight * value.y);
            atomicAdd(denominator + p, weight);
        }
    }
}
__global__ void csBm3dNormalizeKernel(const float2* input, const float2* numerator,
    const float* denominator, int count, float2* output) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < count) output[p] = denominator[p] > 0 ? csScale(numerator[p], 1.0F / denominator[p]) : input[p];
}
class ComplexBm3dWorkspace {
public:
    bool filter(float2* components, int width, int height, const PhaseEnhancementOptions& options,
                cudaStream_t stream, std::string* error) {
        if (!validatePhaseEnhancement(options, error)) return false;
        if (!hasActiveBm3d(options)) return true;
        if (!components || width <= 0 || height <= 0) { setError(error, "Invalid complex BM3D input."); return false; }
        const auto& b = options.bm3d; const int size = b.blockSize, step = b.blockStep, radius = b.searchWindow / 2;
        if (width < size || height < size) return true;
        const std::size_t pixels = static_cast<std::size_t>(width) * height;
        if (pixels > INT_MAX) { setError(error, "Complex BM3D image is too large."); return false; }
        const int halo = ((4 * radius + 2 * (size - 1) + step - 1) / step) * step;
        const int center = std::max(step, (128 / step) * step);
        const int maximumWidth = std::min(width, center + 2 * halo), maximumHeight = std::min(height, center + 2 * halo);
        const std::size_t tilePixels = static_cast<std::size_t>(maximumWidth) * maximumHeight;
        const std::size_t patches = static_cast<std::size_t>(maximumWidth - size + 1) * (maximumHeight - size + 1);
        const std::size_t references = static_cast<std::size_t>((maximumWidth - size + step - 1) / step + 1)
            * ((maximumHeight - size + step - 1) / step + 1);
        if (!csEnsure(input_, pixels, error) || !csEnsure(output_, pixels, error) || !csEnsure(tile_, tilePixels, error)
            || !csEnsure(basic_, tilePixels, error) || !csEnsure(final_, tilePixels, error) || !csEnsure(numerator_, tilePixels, error)
            || !csEnsure(denominator_, tilePixels, error) || !csEnsure(noisyFeatures_, patches * size * size, error)
            || !csEnsure(basicFeatures_, patches * size * size, error) || !csEnsure(groups_, references * 32, error)
            || !csEnsure(sizes_, references, error) || !csEnsure(spatial_, 80, error) || !csEnsure(group_, 1365, error)
            || !csEnsure(window_, 80, error)) return false;
        if (!matricesReady_ || beta_ != b.kaiserBeta) {
            csBm3dMatricesKernel<<<6, 256, 0, stream>>>(spatial_.data(), group_.data(), window_.data(), static_cast<float>(b.kaiserBeta));
            matricesReady_ = true; beta_ = b.kaiserBeta;
        }
        const int blocks = static_cast<int>((pixels + 255) / 256);
        const bool normalized = b.inputSource == ComplexInputSource::NormalizedComponents;
        csPrepareKernel<<<blocks, 256, 0, stream>>>(components, pixels, normalized, input_.data());
        if (!noise_.resolve(input_.data(), width, height, b.automaticNoise, b.noiseSigma, b.noiseFloor, stream, error)) return false;
        for (int y = 0; y < height; y += center) for (int x = 0; x < width; x += center) {
            const int left = std::max(0, x - halo), top = std::max(0, y - halo);
            const int cw = std::min(center, width - x), ch = std::min(center, height - y);
            const int tw = std::min(width, x + cw + halo) - left, th = std::min(height, y + ch + halo) - top;
            const int count = tw * th, featureCount = (tw - size + 1) * (th - size + 1);
            const int columns = (tw - size + step - 1) / step + 1, rows = (th - size + step - 1) / step + 1;
            const int refCount = columns * rows, tileBlocks = (count + 255) / 256;
            if (!checkCuda(cudaMemcpy2DAsync(tile_.data(), tw * sizeof(float2), input_.data() + static_cast<std::size_t>(top) * width + left,
                    width * sizeof(float2), tw * sizeof(float2), th, cudaMemcpyDeviceToDevice, stream), "complex BM3D tile input", error)) return false;
            csBm3dFeaturesKernel<<<featureCount, 64, 0, stream>>>(tile_.data(), tw, th, size, spatial_.data(), noisyFeatures_.data());
            for (int stage = 0; stage < 2; ++stage) {
                if (stage) csBm3dFeaturesKernel<<<featureCount, 64, 0, stream>>>(basic_.data(), tw, th, size, spatial_.data(), basicFeatures_.data());
                csBm3dMatchKernel<<<(refCount + 3) / 4, 128, 0, stream>>>(stage ? basicFeatures_.data() : noisyFeatures_.data(),
                    tw, th, size, step, b.searchStep, columns, refCount, radius,
                    stage ? b.maxGroupSizeWiener : b.maxGroupSizeHard, noise_.data(),
                    static_cast<float>(stage ? b.matchThresholdWienerFactor : b.matchThresholdHardFactor),
                    static_cast<float>(stage ? 0 : b.prefilterThreshold), groups_.data(), sizes_.data());
                if (!checkCuda(cudaMemsetAsync(numerator_.data(), 0, count * sizeof(float2), stream), "complex BM3D clear numerator", error)
                    || !checkCuda(cudaMemsetAsync(denominator_.data(), 0, count * sizeof(float), stream), "complex BM3D clear denominator", error)) return false;
                if (stage) csBm3dCollaborativeKernel<true><<<refCount, 64, 0, stream>>>(noisyFeatures_.data(), basicFeatures_.data(),
                    groups_.data(), sizes_.data(), tw, size, noise_.data(), 0, spatial_.data(), group_.data(), window_.data(), numerator_.data(), denominator_.data());
                else csBm3dCollaborativeKernel<false><<<refCount, 64, 0, stream>>>(noisyFeatures_.data(), nullptr,
                    groups_.data(), sizes_.data(), tw, size, noise_.data(), static_cast<float>(b.hardThreshold),
                    spatial_.data(), group_.data(), window_.data(), numerator_.data(), denominator_.data());
                csBm3dNormalizeKernel<<<tileBlocks, 256, 0, stream>>>(tile_.data(), numerator_.data(), denominator_.data(), count,
                    stage ? final_.data() : basic_.data());
                if (!checkCuda(cudaGetLastError(), "complex BM3D collaborative filtering", error)) return false;
            }
            if (!checkCuda(cudaMemcpy2DAsync(output_.data() + static_cast<std::size_t>(y) * width + x, width * sizeof(float2),
                    final_.data() + (y - top) * tw + x - left, tw * sizeof(float2), cw * sizeof(float2), ch,
                    cudaMemcpyDeviceToDevice, stream), "complex BM3D tile output", error)) return false;
        }
        csRecoverKernel<<<blocks, 256, 0, stream>>>(output_.data(), pixels, normalized, components);
        return checkCuda(cudaGetLastError(), "complex BM3D C/S recovery", error);
    }
private:
    bool matricesReady_ = false; double beta_ = -1;
    DeviceBuffer<float2> input_, output_, tile_, basic_, final_, numerator_, noisyFeatures_, basicFeatures_;
    DeviceBuffer<float> denominator_, spatial_, group_, window_;
    DeviceBuffer<int> groups_; DeviceBuffer<std::uint8_t> sizes_;
    CsNoiseWorkspace noise_;
};

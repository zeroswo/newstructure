// Two-stage floating-point BM3D with orthonormal DCTs in both spatial and group
// dimensions. Included after DeviceBuffer, inside the CUDA anonymous namespace.
// This is the project's DCT variant, not the bior/Haar reference implementation.
// Incomplete blocks are excluded; no zeros or NaNs enter a collaborative transform.
__constant__ float absoluteBm3dSpatialDct[80]; // 4x4 followed by 8x8.
__constant__ float absoluteBm3dGroupDct[1365]; // sizes 1,2,4,8,16,32.
__constant__ float absoluteBm3dKaiser[80];

__device__ int absoluteBm3dAnchor(int index, int length, int blockSize, int step)
{
    return min(index * step, length - blockSize);
}

__global__ void absoluteBm3dOffsetKernel(const float* input, int count, float* offset)
{
    *offset = 0.0F;
    for (int p = 0; p < count; ++p)
        if (isfinite(input[p])) { *offset = input[p]; break; }
}

__global__ void absoluteBm3dFeaturesKernel(
    const float* input, int width, int height, int blockSize, int step, int columns,
    const float* offset, float* features, std::uint8_t* valid)
{
    const int anchor = blockIdx.x, t = threadIdx.x;
    const int x = absoluteBm3dAnchor(anchor % columns, width, blockSize, step);
    const int y = absoluteBm3dAnchor(anchor / columns, height, blockSize, step);
    const int count = blockSize * blockSize, base = blockSize == 4 ? 0 : 16;
    __shared__ float pixels[64], rows[64];
    __shared__ int incomplete;
    if (t == 0) incomplete = 0;
    __syncthreads();
    float value = t < count ? input[(y + t / blockSize) * width + x + t % blockSize] : 0.0F;
    if (t < count && !isfinite(value)) atomicExch(&incomplete, 1);
    pixels[t] = t < count && isfinite(value) ? value - *offset : 0.0F;
    __syncthreads();
    if (t == 0) valid[anchor] = incomplete ? 0U : 1U;
    if (incomplete || t >= count) rows[t] = 0.0F;
    else {
        float sum = 0.0F;
        const int kx = t % blockSize, py = t / blockSize;
        for (int px = 0; px < blockSize; ++px)
            sum += absoluteBm3dSpatialDct[base + kx * blockSize + px] * pixels[py * blockSize + px];
        rows[t] = sum;
    }
    __syncthreads();
    float sum = 0.0F;
    if (!incomplete && t < count) {
        const int kx = t % blockSize, ky = t / blockSize;
        for (int py = 0; py < blockSize; ++py)
            sum += absoluteBm3dSpatialDct[base + ky * blockSize + py] * rows[py * blockSize + kx];
    }
    features[static_cast<std::size_t>(anchor) * 64 + t] = sum;
}

// One warp per reference. All lanes participate in each distance reduction;
// lane zero retains the closest candidates, ordered by distance then anchor ID.
__global__ void absoluteBm3dMatchKernel(
    const float* features, const std::uint8_t* valid, int anchors, int columns,
    int width, int height, int blockSize, int step, int radius, int maximumGroup,
    float mseLimit, float prefilter, int* groups, std::uint8_t* sizes)
{
    const int lane = threadIdx.x % 32;
    const int anchor = blockIdx.x * 4 + threadIdx.x / 32;
    if (anchor >= anchors) return;
    if (!valid[anchor]) { if (lane == 0) sizes[anchor] = 0; return; }
    const int ax = anchor % columns, ay = anchor / columns;
    const int rows = (anchors + columns - 1) / columns;
    const int x = absoluteBm3dAnchor(ax, width, blockSize, step);
    const int y = absoluteBm3dAnchor(ay, height, blockSize, step);
    const int reach = (radius + step - 1) / step + 1;
    int ids[32], used = 0;
    float distances[32];
    for (int by = max(0, ay - reach); by <= min(rows - 1, ay + reach); ++by) {
        if (abs(absoluteBm3dAnchor(by, height, blockSize, step) - y) > radius) continue;
        for (int bx = max(0, ax - reach); bx <= min(columns - 1, ax + reach); ++bx) {
            if (abs(absoluteBm3dAnchor(bx, width, blockSize, step) - x) > radius) continue;
            const int other = by * columns + bx;
            if (!valid[other]) continue;
            float distance = 0.0F;
            for (int k = lane; k < blockSize * blockSize; k += 32) {
                float a = features[static_cast<std::size_t>(anchor) * 64 + k];
                float b = features[static_cast<std::size_t>(other) * 64 + k];
                if (fabsf(a) < prefilter) a = 0.0F;
                if (fabsf(b) < prefilter) b = 0.0F;
                distance += (a - b) * (a - b);
            }
            for (int shift = 16; shift; shift /= 2)
                distance += __shfl_down_sync(0xffffffffU, distance, shift);
            if (lane == 0) {
                distance /= blockSize * blockSize;
                if (distance <= mseLimit) {
                    int at = used;
                    while (at > 0 && (distance < distances[at - 1]
                        || (distance == distances[at - 1] && other < ids[at - 1]))) --at;
                    if (at < maximumGroup) {
                        for (int j = min(used, maximumGroup - 1); j > at; --j) {
                            distances[j] = distances[j - 1]; ids[j] = ids[j - 1];
                        }
                        distances[at] = distance; ids[at] = other;
                        used = min(used + 1, maximumGroup);
                    }
                }
            }
        }
    }
    if (lane == 0) {
        int n = 1;
        while (n * 2 <= used) n *= 2;
        sizes[anchor] = used ? n : 0;
        for (int j = 0; j < n && used; ++j)
            groups[static_cast<std::size_t>(anchor) * 32 + j] = ids[j];
    }
}

template<bool Wiener>
__global__ void absoluteBm3dCollaborativeKernel(
    const float* noisy, const float* basic, const int* groups, const std::uint8_t* sizes,
    int columns, int width, int height, int blockSize, int step, float sigmaSquared,
    float hardThreshold, float* numerator, float* denominator)
{
    const int anchor = blockIdx.x, t = threadIdx.x, n = sizes[anchor];
    if (n == 0) return;
    const int groupBase = (n * n - 1) / 3;
    const int spatialBase = blockSize == 4 ? 0 : 16, count = blockSize * blockSize;
    __shared__ float spectrum[32 * 64], frequency[32 * 64], rows[32 * 64], reliability[64];
    float energy = 0.0F;
    for (int k = 0; k < n; ++k) {
        float c = 0.0F, pilot = 0.0F;
        if (t < count) for (int j = 0; j < n; ++j) {
            const int other = groups[static_cast<std::size_t>(anchor) * 32 + j];
            const float dct = absoluteBm3dGroupDct[groupBase + k * n + j];
            c += dct * noisy[static_cast<std::size_t>(other) * 64 + t];
            if constexpr (Wiener) pilot += dct * basic[static_cast<std::size_t>(other) * 64 + t];
        }
        if constexpr (Wiener) {
            const float power = pilot * pilot;
            // Preserve the group mean so subtracting a numerical offset cannot
            // change the result or introduce tile-dependent coordinate bias.
            const float gain = t == 0 && k == 0 ? 1.0F : power / (power + sigmaSquared);
            spectrum[k * 64 + t] = c * gain;
            if (t < count) energy += gain * gain;
        } else {
            const bool keep = t < count && ((t == 0 && k == 0) || fabsf(c) >= hardThreshold);
            spectrum[k * 64 + t] = keep ? c : 0.0F;
            energy += keep ? 1.0F : 0.0F;
        }
    }
    reliability[t] = energy;
    __syncthreads();
    for (int stride = 32; stride; stride /= 2) {
        if (t < stride) reliability[t] += reliability[t + stride];
        __syncthreads();
    }
    // The common sigma^2 factor cancels in aggregation; omit it for stability.
    const float groupWeight = reliability[0] > 0.0F ? 1.0F / reliability[0] : 1.0F;
    for (int j = 0; j < n; ++j) {
        float sum = 0.0F;
        for (int k = 0; k < n; ++k)
            sum += absoluteBm3dGroupDct[groupBase + k * n + j] * spectrum[k * 64 + t];
        frequency[j * 64 + t] = sum;
    }
    __syncthreads();
    for (int j = 0; j < n; ++j) {
        float sum = 0.0F;
        if (t < count) {
            const int px = t % blockSize, ky = t / blockSize;
            for (int kx = 0; kx < blockSize; ++kx)
                sum += absoluteBm3dSpatialDct[spatialBase + kx * blockSize + px]
                    * frequency[j * 64 + ky * blockSize + kx];
        }
        rows[j * 64 + t] = sum;
    }
    __syncthreads();
    if (t < count) {
        const int px = t % blockSize, py = t / blockSize;
        const float weight = groupWeight * absoluteBm3dKaiser[spatialBase + t];
        for (int j = 0; j < n; ++j) {
            float value = 0.0F;
            for (int ky = 0; ky < blockSize; ++ky)
                value += absoluteBm3dSpatialDct[spatialBase + ky * blockSize + py]
                    * rows[j * 64 + ky * blockSize + px];
            const int other = groups[static_cast<std::size_t>(anchor) * 32 + j];
            const int x = absoluteBm3dAnchor(other % columns, width, blockSize, step) + px;
            const int y = absoluteBm3dAnchor(other / columns, height, blockSize, step) + py;
            atomicAdd(numerator + y * width + x, weight * value);
            atomicAdd(denominator + y * width + x, weight);
        }
    }
}

__global__ void absoluteBm3dNormalizeKernel(
    const float* input, const float* numerator, const float* denominator,
    const float* offset, int count, float* output)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= count) return;
    const float value = denominator[p] > 0.0F ? numerator[p] / denominator[p] + *offset : input[p];
    output[p] = isfinite(value) ? value : input[p];
}

struct AbsolutePhaseBm3dWorkspace
{
    DeviceBuffer<float> output, tile, basic, finalTile, noisyFeatures, basicFeatures;
    DeviceBuffer<float> numerator, denominator, offset;
    DeviceBuffer<int> groups;
    DeviceBuffer<std::uint8_t> anchorValid, groupSizes;
    bool constantsReady = false;

    bool initializeConstants(std::string* error)
    {
        if (constantsReady) return true;
        float spatial[80], window[80], group[1365];
        const double pi = 3.14159265358979323846;
        const auto bessel = [](double x) {
            double term = 1.0, sum = 1.0;
            for (int k = 1; k < 24; ++k) { term *= x * x / (4.0 * k * k); sum += term; }
            return sum;
        };
        for (int size : {4, 8}) {
            const int base = size == 4 ? 0 : 16;
            double one[8], maximum = 0.0;
            for (int x = 0; x < size; ++x) {
                const double position = 2.0 * x / (size - 1) - 1.0;
                one[x] = bessel(2.0 * std::sqrt(std::max(0.0, 1.0 - position * position))) / bessel(2.0);
                maximum = std::max(maximum, one[x]);
            }
            for (int k = 0; k < size; ++k) for (int x = 0; x < size; ++x) {
                spatial[base + k * size + x] = static_cast<float>(
                    std::sqrt((k ? 2.0 : 1.0) / size) * std::cos(pi * (x + 0.5) * k / size));
                window[base + k * size + x] = static_cast<float>(one[k] * one[x] / (maximum * maximum));
            }
        }
        for (int size = 1; size <= 32; size *= 2)
            for (int k = 0; k < size; ++k) for (int x = 0; x < size; ++x)
                group[(size * size - 1) / 3 + k * size + x] = static_cast<float>(
                    std::sqrt((k ? 2.0 : 1.0) / size) * std::cos(pi * (x + 0.5) * k / size));
        if (!checkCuda(cudaMemcpyToSymbol(absoluteBm3dSpatialDct, spatial, sizeof(spatial)), "BM3D spatial DCT", error)
            || !checkCuda(cudaMemcpyToSymbol(absoluteBm3dGroupDct, group, sizeof(group)), "BM3D group DCT", error)
            || !checkCuda(cudaMemcpyToSymbol(absoluteBm3dKaiser, window, sizeof(window)), "BM3D aggregation window", error)) return false;
        constantsReady = true;
        return true;
    }

    bool apply(float* coordinates, int width, int height, const AbsolutePhaseBm3dOptions& options,
               cudaStream_t stream, std::string* error)
    {
        if (options.noiseSigma == 0.0 || width < options.blockSize || height < options.blockSize) return true;
        if (!initializeConstants(error)) return false;
        const int step = options.blockStep, size = options.blockSize, radius = options.searchWindow / 2;
        // Each stage can depend on samples 2*radius + size-1 away. Halo covers
        // both stages; alignment preserves the global reference/candidate lattice.
        const int halo = ((4 * radius + 2 * (size - 1) + step - 1) / step) * step;
        const int centerSize = (512 / step) * step;
        const int maximumWidth = std::min(width, centerSize + 2 * halo);
        const int maximumHeight = std::min(height, centerSize + 2 * halo);
        const std::size_t tileCount = static_cast<std::size_t>(maximumWidth) * maximumHeight;
        const std::size_t anchors = static_cast<std::size_t>((maximumWidth - size + step - 1) / step + 1)
            * ((maximumHeight - size + step - 1) / step + 1);
        const auto ensure = [error](auto& buffer, std::size_t count) {
            return buffer.count() >= count || buffer.allocate(count, error);
        };
        if (!ensure(output, static_cast<std::size_t>(width) * height) || !ensure(tile, tileCount)
            || !ensure(basic, tileCount) || !ensure(finalTile, tileCount)
            || !ensure(numerator, tileCount) || !ensure(denominator, tileCount) || !ensure(offset, 1)
            || !ensure(noisyFeatures, anchors * 64) || !ensure(basicFeatures, anchors * 64)
            || !ensure(groups, anchors * 32) || !ensure(anchorValid, anchors) || !ensure(groupSizes, anchors)) return false;
        const float sigma = static_cast<float>(options.noiseSigma);
        const float variance = std::max(sigma * sigma, 1.0e-20F);
        for (int y = 0; y < height; y += centerSize) for (int x = 0; x < width; x += centerSize) {
            const int left = std::max(0, x - halo), top = std::max(0, y - halo);
            const int cw = std::min(centerSize, width - x), ch = std::min(centerSize, height - y);
            const int tw = std::min(width, x + cw + halo) - left;
            const int th = std::min(height, y + ch + halo) - top;
            const int columns = (tw - size + step - 1) / step + 1;
            const int rows = (th - size + step - 1) / step + 1;
            const int patchCount = columns * rows, pixelCount = tw * th;
            const int pixelBlocks = (pixelCount + kThreadCount - 1) / kThreadCount;
            if (!checkCuda(cudaMemcpy2DAsync(tile.data(), tw * sizeof(float), coordinates + top * width + left,
                    width * sizeof(float), tw * sizeof(float), th, cudaMemcpyDeviceToDevice, stream), "BM3D tile input", error)) return false;
            absoluteBm3dOffsetKernel<<<1, 1, 0, stream>>>(tile.data(), pixelCount, offset.data());
            absoluteBm3dFeaturesKernel<<<patchCount, 64, 0, stream>>>(tile.data(), tw, th, size, step,
                columns, offset.data(), noisyFeatures.data(), anchorValid.data());
            for (int stage = 0; stage < 2; ++stage) {
                if (stage) absoluteBm3dFeaturesKernel<<<patchCount, 64, 0, stream>>>(basic.data(), tw, th,
                    size, step, columns, offset.data(), basicFeatures.data(), anchorValid.data());
                const float* features = stage ? basicFeatures.data() : noisyFeatures.data();
                const int maximumGroup = std::min(options.maxGroupSize, stage ? 32 : 16);
                const float limit = static_cast<float>(stage ? options.matchThresholdWienerFactor
                    : options.matchThresholdHardFactor) * variance;
                absoluteBm3dMatchKernel<<<(patchCount + 3) / 4, 128, 0, stream>>>(features,
                    anchorValid.data(), patchCount, columns, tw, th, size, step, radius, maximumGroup,
                    limit, stage ? 0.0F : 2.0F * sigma, groups.data(), groupSizes.data());
                if (!checkCuda(cudaMemsetAsync(numerator.data(), 0, pixelCount * sizeof(float), stream), "BM3D numerator clear", error)
                    || !checkCuda(cudaMemsetAsync(denominator.data(), 0, pixelCount * sizeof(float), stream), "BM3D denominator clear", error)) return false;
                if (stage) absoluteBm3dCollaborativeKernel<true><<<patchCount, 64, 0, stream>>>(
                    noisyFeatures.data(), basicFeatures.data(), groups.data(), groupSizes.data(), columns,
                    tw, th, size, step, variance, 0.0F, numerator.data(), denominator.data());
                else absoluteBm3dCollaborativeKernel<false><<<patchCount, 64, 0, stream>>>(
                    noisyFeatures.data(), nullptr, groups.data(), groupSizes.data(), columns,
                    tw, th, size, step, variance, static_cast<float>(options.hardThreshold) * sigma,
                    numerator.data(), denominator.data());
                absoluteBm3dNormalizeKernel<<<pixelBlocks, kThreadCount, 0, stream>>>(tile.data(),
                    numerator.data(), denominator.data(), offset.data(), pixelCount,
                    stage ? finalTile.data() : basic.data());
                if (!checkCuda(cudaGetLastError(), "BM3D collaborative stage", error)) return false;
            }
            if (!checkCuda(cudaMemcpy2DAsync(output.data() + y * width + x, width * sizeof(float),
                finalTile.data() + (y - top) * tw + x - left, tw * sizeof(float), cw * sizeof(float), ch,
                cudaMemcpyDeviceToDevice, stream), "BM3D tile output", error)) return false;
        }
        // All tiles read the same immutable Gaussian-filled map.
        return checkCuda(cudaMemcpyAsync(coordinates, output.data(), static_cast<std::size_t>(width) * height * sizeof(float),
            cudaMemcpyDeviceToDevice, stream), "BM3D coordinate output", error);
    }
};

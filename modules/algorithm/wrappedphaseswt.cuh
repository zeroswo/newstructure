// Included inside the CUDA implementation's anonymous namespace, after DeviceBuffer.
// Orthogonal undecimated db/sym filter banks: synthesis is the analysis adjoint.
// No modulation weighting or pixel rejection is performed here.
__device__ __constant__ float kSwtSym4Low[8] = {
    -0.07576571478927333F, -0.02963552764599851F,
     0.49761866763201545F,  0.80373875180591610F,
     0.29785779560527736F, -0.09921954357684722F,
    -0.01260396726203783F,  0.03222310060404270F
};
#include "swtwaveletfilters.cuh"

__device__ int swtReflect(int coordinate, int length)
{
    if (length == 1) return 0;
    const int period = 2 * (length - 1);
    coordinate %= period;
    if (coordinate < 0) coordinate += period;
    return coordinate < length ? coordinate : period - coordinate;
}

__global__ void swtInitializeKernel(const float2* components, int width, int height,
                                    int paddedWidth, int paddedHeight, int originX, int originY,
                                    float2* pairs, bool normalized = false)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= paddedWidth * paddedHeight) return;
    const int x = swtReflect(p % paddedWidth - originX, width);
    const int y = swtReflect(p / paddedWidth - originY, height);
    const float2 pair = components[y * width + x];
    const float radius = normalized ? hypotf(pair.x, pair.y) : 1.0F;
    pairs[p] = normalized && radius <= 1.0e-12F
        ? make_float2(0.0F, 0.0F) : make_float2(pair.x / radius, pair.y / radius);
}

// Compute both filters from each input load (six analysis launches become three).
__global__ void swtAnalyzeKernel(const float2* input, float2* low, float2* high,
                                 int width, int height, int spacing, bool vertical,
                                 int waveletIndex = static_cast<int>(SwtWavelet::Sym4), int filterLength = 8)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= width * height) return;
    const int x = p % width, y = p / width;
    const int length = vertical ? height : width;
    const int center = vertical ? y : x;
    float2 lowValue = make_float2(0.0F, 0.0F);
    float2 highValue = make_float2(0.0F, 0.0F);
    for (int k = 0; k < filterLength; ++k) {
        int source = (center - spacing * k) % length;
        if (source < 0) source += length;
        const float lowCoefficient = 0.7071067811865475244F * kSwtLowFilters[waveletIndex][k];
        const float highCoefficient = 0.7071067811865475244F
            * ((k & 1) ? 1.0F : -1.0F) * kSwtLowFilters[waveletIndex][filterLength - 1 - k];
        const float2 sample = input[vertical ? source * width + x : y * width + source];
        lowValue.x += lowCoefficient * sample.x;
        lowValue.y += lowCoefficient * sample.y;
        highValue.x += highCoefficient * sample.x;
        highValue.y += highCoefficient * sample.y;
    }
    // A singleton axis has exactly zero high-pass response. Avoid turning
    // roundoff in the zero-sum filter into noise at very large strengths.
    if (length == 1) highValue = make_float2(0.0F, 0.0F);
    low[p] = lowValue;
    high[p] = highValue;
}

// Sum the adjoint low/high branches in registers. The vertical pass reconstructs
// both horizontal branches together; the horizontal pass has one output.
__global__ void swtSynthesizeKernel(const float2* low0, const float2* high0,
                                    const float2* low1, const float2* high1,
                                    float2* output0, float2* output1,
                                    int width, int height, int spacing, bool vertical,
                                    int waveletIndex = static_cast<int>(SwtWavelet::Sym4), int filterLength = 8)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= width * height) return;
    const int x = p % width, y = p / width;
    const int length = vertical ? height : width;
    const int center = vertical ? y : x;
    float2 l0 = make_float2(0.0F, 0.0F), h0 = l0, l1 = l0, h1 = l0;
    for (int k = 0; k < filterLength; ++k) {
        const int source = (center + spacing * k) % length;
        const int index = vertical ? source * width + x : y * width + source;
        const float lc = 0.7071067811865475244F * kSwtLowFilters[waveletIndex][k];
        const float hc = 0.7071067811865475244F
            * ((k & 1) ? 1.0F : -1.0F) * kSwtLowFilters[waveletIndex][filterLength - 1 - k];
        const float2 a = low0[index], b = high0[index];
        l0.x += lc * a.x; l0.y += lc * a.y;
        h0.x += hc * b.x; h0.y += hc * b.y;
        if (output1) {
            const float2 c = low1[index], d = high1[index];
            l1.x += lc * c.x; l1.y += lc * c.y;
            h1.x += hc * d.x; h1.y += hc * d.y;
        }
    }
    output0[p] = make_float2(l0.x + h0.x, l0.y + h0.y);
    if (output1) output1[p] = make_float2(l1.x + h1.x, l1.y + h1.y);
}

__host__ __device__ unsigned swtSampleHash(unsigned value)
{
    value ^= value >> 16; value *= 0x7feb352dU;
    value ^= value >> 15; value *= 0x846ca68bU;
    return value ^ (value >> 16);
}

// One reproducible, jittered sample per 2-D cell, including narrow/small images.
// Flattened regular strides can otherwise sample only two columns of a 2048² ROI.
__host__ __device__ int2 swtSamplePosition(int i, int width, int height,
                                          int columns, int rows)
{
    const int column = i % columns, row = i / columns;
    const int x0 = static_cast<long long>(column) * width / columns;
    const int x1 = static_cast<long long>(column + 1) * width / columns;
    const int y0 = static_cast<long long>(row) * height / rows;
    const int y1 = static_cast<long long>(row + 1) * height / rows;
    return make_int2(x0 + swtSampleHash(static_cast<unsigned>(i) + 1U) % (x1 - x0),
                    y0 + swtSampleHash(static_cast<unsigned>(i) ^ 0xa511e9b3U) % (y1 - y0));
}

__global__ void swtSampleKernel(const float2* detail, int paddedWidth,
                                int originX, int originY, int width, int height, int columns, int rows,
                                int channel,
                                float* samples)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= columns * rows) return;
    const int2 position = swtSamplePosition(i, width, height, columns, rows);
    const float2 pair = detail[(position.y + originY) * paddedWidth + position.x + originX];
    const float value = channel == 0 ? pair.x : pair.y;
    samples[i] = value;
}

__global__ void swtMedianKernel(const float* sorted, int count, float* median)
{
    const int lower = (count - 1) / 2;
    *median = count % 2 ? sorted[lower] : 0.5F * (sorted[lower] + sorted[lower + 1]);
}

__global__ void swtDeviationKernel(float* samples, int count, const float* center)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < count) samples[p] = fabsf(samples[p] - *center);
}

__global__ void swtThresholdKernel(const float* statistics, float multiplier, float* threshold)
{
    *threshold = multiplier * (hypotf(statistics[2], statistics[3])
        / (0.6744897501960817F * 1.4142135623730951F));
}

// One cooperative block per coefficient: exact centered MAD in each channel.
// The transform's periodic extended domain is used here, with an extra real-input
// halo for the statistics window so artificial wrap-around cannot reach the ROI.
template<int ItemsPerThread>
__global__ void swtLocalThresholdKernel(const float2* hh, int width, int height,
                                       int windowSize, float multiplier, float* thresholds)
{
    constexpr int threads = 64;
    using Sort = cub::BlockRadixSort<float, threads, ItemsPerThread>;
    __shared__ typename Sort::TempStorage sorting;
    __shared__ float center;
    __shared__ float mad[2];
    const int p = blockIdx.x;
    const int x = p % width, y = p / width;
    const int radius = windowSize / 2, samples = windowSize * windowSize;
    const float infinity = __int_as_float(0x7f800000);
    for (int channel = 0; channel < 2; ++channel) {
        float original[ItemsPerThread], keys[ItemsPerThread];
        for (int item = 0; item < ItemsPerThread; ++item) {
            const int index = threadIdx.x * ItemsPerThread + item;
            float value = infinity;
            if (index < samples) {
                int sx = (x + index % windowSize - radius) % width;
                int sy = (y + index / windowSize - radius) % height;
                if (sx < 0) sx += width;
                if (sy < 0) sy += height;
                const float2 pair = hh[sy * width + sx];
                value = channel == 0 ? pair.x : pair.y;
            }
            original[item] = keys[item] = value;
        }
        Sort(sorting).Sort(keys);
        for (int item = 0; item < ItemsPerThread; ++item)
            if (threadIdx.x * ItemsPerThread + item == samples / 2) center = keys[item];
        __syncthreads();
        for (int item = 0; item < ItemsPerThread; ++item)
            keys[item] = threadIdx.x * ItemsPerThread + item < samples
                ? fabsf(original[item] - center) : infinity;
        Sort(sorting).Sort(keys);
        for (int item = 0; item < ItemsPerThread; ++item)
            if (threadIdx.x * ItemsPerThread + item == samples / 2) mad[channel] = keys[item];
        __syncthreads(); // Also protects TempStorage reuse for the next channel.
    }
    if (threadIdx.x == 0)
        thresholds[p] = multiplier * (hypotf(mad[0], mad[1])
            / (0.6744897501960817F * 1.4142135623730951F));
}

__global__ void swtShrinkKernel(float2* detail0, float2* detail1, float2* detail2,
                                int count, const float* deviceThreshold,
                                bool spatialThreshold = false)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= count) return;
    const float threshold = deviceThreshold[spatialThreshold ? p : 0];
    if (threshold == 0.0F) return;
    float2* details[] = {detail0, detail1, detail2};
    for (int band = 0; band < 3; ++band) {
        const float2 pair = details[band][p];
        const float radius = hypotf(pair.x, pair.y);
        const float factor = radius > threshold ? 1.0F - threshold / radius : 0.0F;
        details[band][p] = make_float2(factor * pair.x, factor * pair.y);
    }
}

struct SwtJointDetails
{
    float2* bands[3][3]; // Frequency, then LH/HL/HH; each pair is (C,S).
};

__global__ void swtJointShrinkKernel(SwtJointDetails details, int count,
                                     const float* noise, int noiseStride,
                                     float multiplier, bool spatialNoise)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= count || multiplier == 0.0F) return;
    float sigma[3];
    bool anyNoise = false;
    for (int f = 0; f < 3; ++f) {
        const float value = noise[static_cast<std::size_t>(f) * noiseStride + (spatialNoise ? p : 0)];
        if (!isfinite(value) || value < 0.0F) return;
        anyNoise |= value > 0.0F;
        sigma[f] = fmaxf(value, 1.0e-12F);
    }
    if (!anyNoise) return;
    // sqrt(3) compensates for grouping three pairs instead of one: duplicated
    // frequency data retains the original alpha convention. No phase averaging.
    const float threshold = multiplier * 1.7320508075688772F;
    for (int band = 0; band < 3; ++band) {
        float radius = 0.0F;
        float2 pairs[3];
        for (int f = 0; f < 3; ++f) {
            pairs[f] = details.bands[f][band][p];
            radius = hypotf(radius, hypotf(pairs[f].x, pairs[f].y) / sigma[f]);
        }
        if (!isfinite(radius)) continue;
        const float factor = radius > threshold ? 1.0F - threshold / radius : 0.0F;
        for (int f = 0; f < 3; ++f)
            details.bands[f][band][p] = make_float2(factor * pairs[f].x, factor * pairs[f].y);
    }
}

__global__ void swtRecoverKernel(const float2* pairs, int paddedWidth, int originX, int originY,
                                 int width, int height, float2* components, bool normalized = false)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= width * height) return;
    const float2 pair = pairs[(p / width + originY) * paddedWidth + p % width + originX];
    // Preserve the input on degeneration. In normalized mode inverse-scale by
    // the saved pre-SWT amplitude; do not unit-normalize the filtered pair again.
    if (isfinite(pair.x) && isfinite(pair.y) && hypotf(pair.x, pair.y) > 1.0e-12F) {
        const float radius = normalized ? hypotf(components[p].x, components[p].y) : 1.0F;
        components[p] = make_float2(radius * pair.x, radius * pair.y);
    }
}

class SwtWorkspace
{
public:
    bool initialize(int width, int height, int levels, std::string* error,
                    int noiseWindowSize = 0, SwtWavelet wavelet = SwtWavelet::Sym4)
    {
        const int filterLength = swtFilterLength(wavelet);
        if (width <= 0 || height <= 0 || levels < 1 || levels > kMaximumSwtLevels || filterLength == 0
            || (noiseWindowSize != 0 && (noiseWindowSize < kMinimumSwtNoiseWindowSize
                || noiseWindowSize > kMaximumSwtNoiseWindowSize || noiseWindowSize % 2 == 0))) {
            setError(error, "Invalid SWT workspace dimensions or levels.");
            return false;
        }
        const int halo = (filterLength - 1) * ((1 << levels) - 1) + noiseWindowSize / 2;
        const long long multiple = 1 << levels;
        long long pw = ((static_cast<long long>(width) + 2 * halo + multiple - 1)
                              / multiple) * multiple;
        long long ph = ((static_cast<long long>(height) + 2 * halo + multiple - 1)
                              / multiple) * multiple;
        int originX = halo, originY = halo;
        if (pw <= 0 || ph <= 0 || pw * ph > INT_MAX - kThreadCount) {
            setError(error, "The padded SWT component image is too large.");
            return false;
        }
        paddedWidth_ = static_cast<int>(pw); paddedHeight_ = static_cast<int>(ph);
        count_ = paddedWidth_ * paddedHeight_;
        blocks_ = static_cast<int>((static_cast<long long>(count_) + kThreadCount - 1)
                                  / kThreadCount);
        for (auto& buffer : approximation_)
            if (!ensureCapacity(buffer, count_, error)) return false;
        for (auto& buffer : scratch_)
            if (!ensureCapacity(buffer, count_, error)) return false;
        for (int j = 0; j < levels; ++j)
            for (auto& buffer : details_[j])
                if (!ensureCapacity(buffer, count_, error)) return false;
        width_ = width; height_ = height; levels_ = levels; halo_ = halo;
        wavelet_ = wavelet; filterLength_ = filterLength;
        originX_ = originX; originY_ = originY;
        if (static_cast<long long>(width) * height <= 4096) {
            sampleColumns_ = width; sampleRows_ = height;
        } else {
            sampleColumns_ = std::min(width, std::max(1, std::min(4096,
                static_cast<int>(std::sqrt(4096.0 * width / height)))));
            sampleRows_ = std::min(height, 4096 / sampleColumns_);
        }
        sampleCount_ = sampleColumns_ * sampleRows_;
        return ensureCapacity(samples_, sampleCount_, error)
            && ensureCapacity(sorted_, sampleCount_, error)
            && ensureCapacity(statistics_, 4, error)
            && ensureCapacity(thresholds_, kMaximumSwtLevels, error)
            && (noiseWindowSize == 0 || ensureCapacity(localThresholds_, count_, error));
    }

    bool filter(float2* components, const PhaseEnhancementOptions& options,
                cudaStream_t stream, std::string* error, int frequencyCount = 1)
    {
        if (frequencyCount != 1 && frequencyCount != kFrequencyCount) {
            setError(error, "SWT supports one frequency or a joint group of three.");
            return false;
        }
        const bool joint = frequencyCount == kFrequencyCount;
        auto validatedOptions = options;
        validatedOptions.enableSwt = true;
        if (!validatePhaseEnhancement(validatedOptions, error)) return false;
        const bool local = options.swtNoiseEstimation == SwtNoiseEstimation::SlidingWindow;
        const int window = local ? options.swtNoiseWindowSize : 0;
        // Standalone callers may switch the estimation mode on an existing workspace.
        if ((levels_ != options.swtLevels || wavelet_ != options.swtWavelet
                || halo_ != (swtFilterLength(options.swtWavelet) - 1) * ((1 << options.swtLevels) - 1) + window / 2)
            && !initialize(width_, height_, options.swtLevels, error, window, options.swtWavelet)) return false;
        bool anyWeight = false;
        for (int j = 0; j < options.swtLevels; ++j) anyWeight |= options.swtLayerWeights[j] > 0.0;
        if (options.swtStrength == 0.0 || !anyWeight || width_ * height_ == 1) return true;
        if (!ensureCapacity(thresholds_, frequencyCount * kMaximumSwtLevels, error)
            || (local && !ensureCapacity(localThresholds_, static_cast<std::size_t>(frequencyCount) * count_, error))) return false;
        if (joint) {
            for (int f = 0; f < frequencyCount; ++f) {
                if (!ensureCapacity(jointApproximation_[f], count_, error)) return false;
                if (f > 0)
                    for (int j = 0; j < levels_; ++j)
                        for (int band = 0; band < 3; ++band)
                            if (!ensureCapacity(detail(f, j, band), count_, error)) return false;
            }
        }
        const std::size_t pixels = static_cast<std::size_t>(width_) * height_;
        float2* current = nullptr;
        float2* next = nullptr;
        // Reuse the analysis/synthesis scratch arrays; retain only each
        // frequency's detail coefficients and final low-pass approximation.
        for (int f = 0; f < frequencyCount; ++f) {
            swtInitializeKernel<<<blocks_, kThreadCount, 0, stream>>>(components + f * pixels, width_, height_,
                paddedWidth_, paddedHeight_, originX_, originY_, approximation_[0].data(),
                options.swtInputSource == SwtInputSource::NormalizedComponents);
            current = approximation_[0].data();
            next = approximation_[1].data();
            for (int j = 0; j < levels_; ++j) {
                const int spacing = 1 << j;
                analyze(current, scratch_[0].data(), scratch_[1].data(), spacing, false, stream);
                analyze(scratch_[0].data(), next, detail(f, j, 0).data(), spacing, true, stream);
                analyze(scratch_[1].data(), detail(f, j, 1).data(), detail(f, j, 2).data(), spacing, true, stream);
                if (!checkCuda(cudaGetLastError(), "SWT wavelet analysis", error)) return false;
                std::swap(current, next);
            }
            if (joint && !checkCuda(cudaMemcpyAsync(jointApproximation_[f].data(), current,
                    static_cast<std::size_t>(count_) * sizeof(float2), cudaMemcpyDeviceToDevice, stream),
                    "SWT save joint low-pass approximation", error)) return false;
        }
        // Preserve the existing global sample/MAD path and its numerical behavior.
        for (int f = 0; f < frequencyCount; ++f) {
            for (int j = 0; !local && j < levels_; ++j) {
                const double multiplier = options.swtStrength * options.swtLayerWeights[j];
                if (multiplier == 0.0) continue;
                for (int channel = 0; channel < 2; ++channel) {
                    const int sampleBlocks = (sampleCount_ + kThreadCount - 1) / kThreadCount;
                    swtSampleKernel<<<sampleBlocks, kThreadCount, 0, stream>>>(
                        detail(f, j, 2).data(), paddedWidth_, originX_, originY_, width_, height_,
                        sampleColumns_, sampleRows_, channel, samples_.data());
                    if (!median(stream, statistics_.data() + channel, error)) return false;
                    swtDeviationKernel<<<sampleBlocks, kThreadCount, 0, stream>>>(
                        samples_.data(), sampleCount_, statistics_.data() + channel);
                    if (!median(stream, statistics_.data() + 2 + channel, error)) return false;
                }
                swtThresholdKernel<<<1, 1, 0, stream>>>(statistics_.data(),
                    joint ? 1.0F : static_cast<float>(multiplier), thresholds_.data() + f * kMaximumSwtLevels + j);
            }
        }
        for (int j = 0; j < levels_; ++j) {
            if (options.swtStrength * options.swtLayerWeights[j] == 0.0) continue;
            const float* threshold = thresholds_.data() + j;
            if (local) {
                const float multiplier = joint ? 1.0F : static_cast<float>(options.swtStrength * options.swtLayerWeights[j]);
                for (int f = 0; f < frequencyCount; ++f) {
                    float* noiseMap = localThresholds_.data() + static_cast<std::size_t>(f) * count_;
                    if (window <= 7)
                        swtLocalThresholdKernel<1><<<count_, 64, 0, stream>>>(detail(f, j, 2).data(),
                            paddedWidth_, paddedHeight_, window, multiplier, noiseMap);
                    else if (window <= 15)
                        swtLocalThresholdKernel<4><<<count_, 64, 0, stream>>>(detail(f, j, 2).data(),
                            paddedWidth_, paddedHeight_, window, multiplier, noiseMap);
                    else
                        swtLocalThresholdKernel<16><<<count_, 64, 0, stream>>>(detail(f, j, 2).data(),
                            paddedWidth_, paddedHeight_, window, multiplier, noiseMap);
                    if (!checkCuda(cudaGetLastError(), "SWT local HH MAD", error)) return false;
                }
                threshold = localThresholds_.data();
            }
            // Each level's entire local threshold map is complete before its HH is modified.
            if (joint) {
                SwtJointDetails group{};
                for (int f = 0; f < frequencyCount; ++f)
                    for (int band = 0; band < 3; ++band)
                        group.bands[f][band] = detail(f, j, band).data();
                swtJointShrinkKernel<<<blocks_, kThreadCount, 0, stream>>>(group, count_, threshold,
                    local ? count_ : kMaximumSwtLevels,
                    static_cast<float>(options.swtStrength * options.swtLayerWeights[j]), local);
            } else {
                swtShrinkKernel<<<blocks_, kThreadCount, 0, stream>>>(details_[j][0].data(),
                    details_[j][1].data(), details_[j][2].data(), count_, threshold, local);
            }
            if (!checkCuda(cudaGetLastError(), "SWT coefficient shrinkage", error)) return false;
        }
        for (int f = 0; f < frequencyCount; ++f) {
            if (joint) {
                current = approximation_[0].data();
                next = approximation_[1].data();
                if (!checkCuda(cudaMemcpyAsync(current, jointApproximation_[f].data(),
                        static_cast<std::size_t>(count_) * sizeof(float2), cudaMemcpyDeviceToDevice, stream),
                        "SWT restore joint low-pass approximation", error)) return false;
            }
            for (int j = levels_ - 1; j >= 0; --j) {
                const int spacing = 1 << j;
                swtSynthesizeKernel<<<blocks_, kThreadCount, 0, stream>>>(current,
                    detail(f, j, 0).data(), detail(f, j, 1).data(), detail(f, j, 2).data(),
                    scratch_[0].data(), scratch_[1].data(), paddedWidth_, paddedHeight_, spacing, true,
                    static_cast<int>(wavelet_), filterLength_);
                swtSynthesizeKernel<<<blocks_, kThreadCount, 0, stream>>>(scratch_[0].data(),
                    scratch_[1].data(), nullptr, nullptr, next, nullptr,
                    paddedWidth_, paddedHeight_, spacing, false, static_cast<int>(wavelet_), filterLength_);
                std::swap(current, next);
            }
            const int outputBlocks = static_cast<int>((static_cast<long long>(width_) * height_
                + kThreadCount - 1) / kThreadCount);
            swtRecoverKernel<<<outputBlocks, kThreadCount, 0, stream>>>(current,
                paddedWidth_, originX_, originY_, width_, height_, components + f * pixels,
                options.swtInputSource == SwtInputSource::NormalizedComponents);
        }
        return checkCuda(cudaGetLastError(), "SWT synthesis and C/S amplitude restoration", error);
    }

private:
    DeviceBuffer<float2>& detail(int frequency, int level, int band)
    {
        return frequency == 0 ? details_[level][band] : jointDetails_[frequency - 1][level][band];
    }
    template<typename T>
    static bool ensureCapacity(DeviceBuffer<T>& buffer, std::size_t count, std::string* error)
    {
        return buffer.count() >= count || buffer.allocate(count, error);
    }
    void analyze(const float2* source, float2* low, float2* high, int spacing,
                 bool vertical, cudaStream_t stream)
    {
        swtAnalyzeKernel<<<blocks_, kThreadCount, 0, stream>>>(source, low, high,
            paddedWidth_, paddedHeight_, spacing, vertical, static_cast<int>(wavelet_), filterLength_);
    }
    bool median(cudaStream_t stream, float* result, std::string* error)
    {
        if (sortSampleCount_ != sampleCount_) {
            if (!checkCuda(cub::DeviceRadixSort::SortKeys(nullptr, sortTemporaryBytes_,
                    samples_.data(), sorted_.data(), sampleCount_, 0, 32, stream),
                    "SWT median workspace query", error)
                || !ensureCapacity(sortTemporary_, sortTemporaryBytes_, error)) return false;
            sortSampleCount_ = sampleCount_;
        }
        if (!checkCuda(cub::DeviceRadixSort::SortKeys(sortTemporary_.data(), sortTemporaryBytes_,
                samples_.data(), sorted_.data(), sampleCount_, 0, 32, stream),
                "SWT MAD sorting", error)) return false;
        swtMedianKernel<<<1, 1, 0, stream>>>(sorted_.data(), sampleCount_, result);
        return checkCuda(cudaGetLastError(), "SWT device median", error);
    }
    int width_ = 0, height_ = 0, levels_ = 0, halo_ = 0;
    int filterLength_ = 8;
    SwtWavelet wavelet_ = SwtWavelet::Sym4;
    int originX_ = 0, originY_ = 0;
    int paddedWidth_ = 0, paddedHeight_ = 0, count_ = 0, blocks_ = 0, sampleCount_ = 0;
    int sampleColumns_ = 0, sampleRows_ = 0, sortSampleCount_ = 0;
    std::size_t sortTemporaryBytes_ = 0;
    std::array<DeviceBuffer<float2>, 2> approximation_;
    std::array<DeviceBuffer<float2>, 2> scratch_;
    std::array<std::array<DeviceBuffer<float2>, 3>, kMaximumSwtLevels> details_;
    std::array<std::array<std::array<DeviceBuffer<float2>, 3>, kMaximumSwtLevels>, 2> jointDetails_;
    std::array<DeviceBuffer<float2>, 3> jointApproximation_;
    DeviceBuffer<float> samples_, sorted_, statistics_, thresholds_, localThresholds_;
    DeviceBuffer<std::uint8_t> sortTemporary_;
};


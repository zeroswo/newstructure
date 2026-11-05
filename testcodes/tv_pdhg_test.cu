#include <cuda_runtime.h>
#include <cufft.h>
#include <complex>
#include <cub/cub.cuh>
#include "phaseenhancement.h"
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int kThreadCount = 256, kFrequencyCount = 3;
void setError(std::string* error, const std::string& message) { if (error) *error = message; }
bool checkCuda(cudaError_t code, const char* operation, std::string* error) {
    if (code == cudaSuccess) return true;
    setError(error, std::string(operation) + ": " + cudaGetErrorString(code)); return false;
}
void cudaRequire(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
template<typename T> class DeviceBuffer {
public:
    ~DeviceBuffer() { if (pointer_) cudaFree(pointer_); }
    bool allocate(std::size_t count, std::string* error) {
        if (pointer_) cudaFree(pointer_);
        pointer_ = nullptr; count_ = 0;
        if (!checkCuda(cudaMalloc(reinterpret_cast<void**>(&pointer_), count * sizeof(T)), "allocate", error)) return false;
        count_ = count; return true;
    }
    T* data() { return pointer_; }
    const T* data() const { return pointer_; }
    std::size_t count() const { return count_; }
private:
    T* pointer_ = nullptr; std::size_t count_ = 0;
};
__global__ void phaseComponentsToWrappedPhaseKernel(const float2* pairs, std::size_t count, float* phase) {
    const std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= count) return;
    const float angle = atan2f(pairs[p].y, pairs[p].x);
    phase[p] = angle < 0 ? angle + 6.283185307179586F : angle;
}
// These are the production CUDA kernels and workspaces, not copied test implementations.
#include "wrappedphasetv.cuh"
#include "wrappedphaseswt.cuh"
#include "complexphasefilter.cuh"
#include "wrappedphasebm3d.cuh"
#include "wrappedphasewff.cuh"
#include "phaseenhancementpipeline.cuh"

PhaseEnhancementOptions tvOptions() {
    PhaseEnhancementOptions options;
    options.enableTv = true;
    options.tvInputSource = TvInputSource::RawComponents;
    options.tvStrength = 0.1; options.tvIterations = 300;
    return options;
}
std::vector<float2> filter(const std::vector<float2>& input, int width, int height,
                          const PhaseEnhancementOptions& options, TvWorkspace& workspace,
                          cudaStream_t stream) {
    require(input.size() == std::size_t(width) * height, "input dimensions");
    DeviceBuffer<float2> device;
    std::string error;
    require(device.allocate(input.size(), &error), error);
    cudaRequire(cudaMemcpyAsync(device.data(), input.data(), input.size() * sizeof(float2), cudaMemcpyHostToDevice, stream));
    require(workspace.filter(device.data(), width, height, options, stream, &error), error);
    std::vector<float2> output(input.size());
    cudaRequire(cudaMemcpyAsync(output.data(), device.data(), input.size() * sizeof(float2), cudaMemcpyDeviceToHost, stream));
    cudaRequire(cudaStreamSynchronize(stream));
    return output;
}
double maximumError(const std::vector<float2>& a, const std::vector<float2>& b) {
    require(a.size() == b.size(), "comparison size");
    double maximum = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
        maximum = std::max(maximum, double(std::max(std::abs(a[i].x - b[i].x), std::abs(a[i].y - b[i].y))));
    return maximum;
}
double energy(const std::vector<float2>& u, const std::vector<float2>& f,
              int width, int height, double strength) {
    double value = 0;
    for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) {
        const int i = y * width + x;
        value += 0.5 * (std::pow(double(u[i].x - f[i].x), 2) + std::pow(double(u[i].y - f[i].y), 2));
        const float2 right = x + 1 < width ? u[i + 1] : u[i];
        const float2 down = y + 1 < height ? u[i + width] : u[i];
        value += strength * std::sqrt(std::pow(double(right.x - u[i].x), 2) + std::pow(double(down.x - u[i].x), 2)
                                    + std::pow(double(right.y - u[i].y), 2) + std::pow(double(down.y - u[i].y), 2));
    }
    return value;
}
void testOptions() {
    auto options = tvOptions(); std::string error;
    require(validatePhaseEnhancement(options, &error), "default TV validation");
    for (double step : {0.0, -0.1, 0.36, std::numeric_limits<double>::infinity()}) {
        options.tvStep = step;
        require(!validatePhaseEnhancement(options, &error), "invalid TV step accepted");
    }
    options = tvOptions(); options.tvIterations = 0;
    require(!validatePhaseEnhancement(options, &error), "zero iterations accepted");
    options.tvIterations = kMaximumTvIterations + 1;
    require(!validatePhaseEnhancement(options, &error), "excessive iterations accepted");
    options = tvOptions(); options.tvStrength = std::numeric_limits<double>::quiet_NaN();
    require(!validatePhaseEnhancement(options, &error), "NaN strength accepted");
    options = tvOptions(); options.tvInputSource = static_cast<TvInputSource>(99);
    require(!validatePhaseEnhancement(options, &error), "invalid source accepted");
    options = tvOptions(); options.tvStrength = 0;
    require(!hasPhaseEnhancement(options), "zero TV does not bypass enhancement");
    options.tvStrength = 0.1;
    require(hasPhaseEnhancement(options), "TV-only does not enable C/S path");
}
void testBypass(TvWorkspace& workspace, cudaStream_t stream) {
    std::vector<float2> input{{1.0F, 0.2F}, {0.8F, -0.3F}, {0.0F, 0.0F}};
    auto options = tvOptions(); options.tvStrength = 0;
    auto output = filter(input, 3, 1, options, workspace, stream);
    require(std::memcmp(input.data(), output.data(), input.size() * sizeof(float2)) == 0, "zero lambda changed data");
    options = tvOptions(); options.enableTv = false;
    output = filter(input, 1, 3, options, workspace, stream);
    require(std::memcmp(input.data(), output.data(), input.size() * sizeof(float2)) == 0, "disabled TV changed data");
    options = tvOptions(); options.tvInputSource = TvInputSource::NormalizedComponents;
    input.resize(1); output = filter(input, 1, 1, options, workspace, stream);
    require(std::memcmp(input.data(), output.data(), sizeof(float2)) == 0, "singleton changed data");
}
void testClosedForm(TvWorkspace& workspace, cudaStream_t stream) {
    const std::vector<float2> input{{1.0F, 1.0F}, {3.0F, 2.0F}};
    for (double strength : {0.1, 2.0}) {
        auto options = tvOptions(); options.tvStrength = strength;
        const double d = std::sqrt(5.0), scale = std::min(strength / d, 0.5);
        const std::vector<float2> exact{{float(1 + 2 * scale), float(1 + scale)},
                                      {float(3 - 2 * scale), float(2 - scale)}};
        require(maximumError(filter(input, 2, 1, options, workspace, stream), exact) < 3e-5, "horizontal two-pixel closed form");
        require(maximumError(filter(input, 1, 2, options, workspace, stream), exact) < 3e-5, "vertical two-pixel closed form");
    }
}
void testConstantAndNormalization(TvWorkspace& workspace, cudaStream_t stream) {
    const std::vector<float2> constant(63, make_float2(0.6F, 0.8F));
    auto options = tvOptions();
    require(maximumError(filter(constant, 9, 7, options, workspace, stream), constant) < 2e-6, "constant field drift");
    std::vector<float2> input, scaled;
    for (int i = 0; i < 63; ++i) {
        const float angle = float(0.13 * std::sin(i * 1.7));
        input.push_back(make_float2(std::cos(angle), std::sin(angle)));
        const float amplitude = float(1 + i % 7);
        scaled.push_back(make_float2(amplitude * input.back().x, amplitude * input.back().y));
    }
    options.tvInputSource = TvInputSource::NormalizedComponents;
    const auto a = filter(input, 9, 7, options, workspace, stream);
    const auto b = filter(scaled, 9, 7, options, workspace, stream);
    double before = 0, after = 0;
    for (int i = 0; i < 63; ++i) {
        const float amplitude = float(1 + i % 7);
        require(std::abs(b[i].x / amplitude - a[i].x) < 2e-5 && std::abs(b[i].y / amplitude - a[i].y) < 2e-5,
                "normalized TV lost amplitude scale invariance");
        before += std::pow(std::atan2(input[i].y, input[i].x), 2);
        after += std::pow(std::atan2(a[i].y, a[i].x), 2);
    }
    require(after < before * 0.7, "wrap-boundary phase noise not reduced");
}
void testRotationAndObjective(TvWorkspace& workspace, cudaStream_t stream) {
    std::vector<float2> input, rotated;
    constexpr float angle = 0.71F;
    const float c = std::cos(angle), s = std::sin(angle);
    for (int i = 0; i < 77; ++i) {
        const float2 p = make_float2(float(1 + 0.2 * std::sin(i * 1.1)), float(0.4 + 0.2 * std::cos(i * 1.9)));
        input.push_back(p); rotated.push_back(make_float2(c * p.x - s * p.y, s * p.x + c * p.y));
    }
    auto options = tvOptions();
    const auto a = filter(input, 11, 7, options, workspace, stream);
    const auto b = filter(rotated, 11, 7, options, workspace, stream);
    std::vector<float2> expected;
    for (const auto p : a) expected.push_back(make_float2(c * p.x - s * p.y, s * p.x + c * p.y));
    require(maximumError(b, expected) < 3e-5, "C/S joint TV is not rotation-equivariant");
    require(energy(a, input, 11, 7, options.tvStrength) < energy(input, input, 11, 7, options.tvStrength), "TV objective did not improve");
    require(maximumError(a, filter(input, 11, 7, options, workspace, stream)) == 0, "workspace reuse changed result");
    filter(input, 7, 11, options, workspace, stream);
    require(maximumError(a, filter(input, 11, 7, options, workspace, stream)) == 0, "dimension switch retained stale state");
}
void testDegeneration(TvWorkspace& workspace, cudaStream_t stream) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float2> input(25, make_float2(1, 0)); input[6] = make_float2(0, 0); input[18] = make_float2(nan, nan);
    auto options = tvOptions(); options.tvInputSource = TvInputSource::NormalizedComponents;
    const auto output = filter(input, 5, 5, options, workspace, stream);
    require(output[6].x == 0 && output[6].y == 0, "zero input acquired phase");
    require(std::isnan(output[18].x) && std::isnan(output[18].y), "invalid input was fabricated");
    for (int i = 0; i < 25; ++i) if (i != 18)
        require(std::isfinite(output[i].x) && std::isfinite(output[i].y), "NaN propagated through TV");
}
void testPipelineOrder(cudaStream_t stream) {
    constexpr int width = 9, height = 7, pixels = width * height;
    std::vector<float2> input;
    for (int f = 0; f < 3; ++f) for (int i = 0; i < pixels; ++i) {
        const float angle = float(0.04 * (i % width) + 0.2 * f + 0.12 * std::sin(1.3 * i));
        input.push_back(make_float2(3 * std::cos(angle), 3 * std::sin(angle)));
    }
    for (bool joint : {false, true}) {
        PhaseEnhancementOptions options = tvOptions(); options.enableSwt = true;
        options.swtLevels = 2; options.swtStrength = 0.5; options.swtJointFrequencies = joint;
        options.tvInputSource = TvInputSource::NormalizedComponents;
        DeviceBuffer<float2> combined, reference; DeviceBuffer<float> phases;
        std::string error;
        require(combined.allocate(input.size(), &error) && reference.allocate(input.size(), &error)
                && phases.allocate(input.size(), &error), error);
        cudaRequire(cudaMemcpyAsync(combined.data(), input.data(), input.size() * sizeof(float2), cudaMemcpyHostToDevice, stream));
        cudaRequire(cudaMemcpyAsync(reference.data(), input.data(), input.size() * sizeof(float2), cudaMemcpyHostToDevice, stream));
        SwtWorkspace swt; TvWorkspace tv; ComplexBm3dWorkspace bm; ComplexWffWorkspace wff;
        require(enhancePhaseComponents(combined.data(), phases.data(), width, height, options, swt, tv, bm, wff, stream, &error), error);
        require(swt.initialize(width, height, options.swtLevels, &error, 0, options.swtWavelet), error);
        if (joint) require(swt.filter(reference.data(), options, stream, &error, 3), error);
        else for (int f = 0; f < 3; ++f) require(swt.filter(reference.data() + f * pixels, options, stream, &error), error);
        for (int f = 0; f < 3; ++f) require(tv.filter(reference.data() + f * pixels, width, height, options, stream, &error), error);
        std::vector<float2> a(input.size()), b(input.size()); std::vector<float> recovered(input.size());
        cudaRequire(cudaMemcpyAsync(a.data(), combined.data(), a.size() * sizeof(float2), cudaMemcpyDeviceToHost, stream));
        cudaRequire(cudaMemcpyAsync(b.data(), reference.data(), b.size() * sizeof(float2), cudaMemcpyDeviceToHost, stream));
        cudaRequire(cudaMemcpyAsync(recovered.data(), phases.data(), recovered.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        cudaRequire(cudaStreamSynchronize(stream));
        require(maximumError(a, b) == 0, "pipeline is not SWT followed by TV");
        for (std::size_t i = 0; i < a.size(); ++i) {
            double phase = std::atan2(double(a[i].y), double(a[i].x)); if (phase < 0) phase += 6.283185307179586;
            require(std::abs(phase - recovered[i]) < 1e-6, "phase recovered before final TV");
        }
    }
}
#include "complex_filter_cases.cuh"
} // namespace

int main() {
    cudaStream_t stream = nullptr;
    try {
        cudaRequire(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        {
            TvWorkspace workspace;
            testOptions(); std::cout << "PASS parameter validation\n";
            testBypass(workspace, stream); std::cout << "PASS exact bypass and singleton\n";
            testClosedForm(workspace, stream); std::cout << "PASS independent two-pixel closed forms and 1D boundaries\n";
            testConstantAndNormalization(workspace, stream); std::cout << "PASS constant, amplitude restoration and circular phase noise\n";
            testRotationAndObjective(workspace, stream); std::cout << "PASS joint rotation invariance, objective and workspace reuse\n";
            testDegeneration(workspace, stream); std::cout << "PASS zero/nonfinite input fallback\n";
            testComplexFilters(stream);
            testPipelinePermutations(stream);
            testPipelinePermutations(stream, true);
            testPipelineOrder(stream); std::cout << "PASS single/joint SWT -> TV -> atan2 order\n";
        }
        cudaRequire(cudaStreamDestroy(stream)); return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << e.what() << '\n'; if (stream) cudaStreamDestroy(stream); return 1;
    }
}

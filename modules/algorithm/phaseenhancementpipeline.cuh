// Included after the shared CUDA kernels and workspaces.
#include "wrappedphasedtcwt.cuh"

// Frequency-major storage: three consecutive width*height C/S planes.
// Reuse one workspace; all submissions remain ordered on the same stream.
template<typename Workspace>
bool filterPhaseFrequencies(Workspace& workspace, float2* components,
                            int width, int height,
                            const PhaseEnhancementOptions& options,
                            cudaStream_t stream, std::string* error)
{
    const std::size_t pixels = static_cast<std::size_t>(width) * height;
    for (int frequency = 0; frequency < kFrequencyCount; ++frequency) {
        if (!workspace.filter(components + frequency * pixels,
                              width, height, options, stream, error)) {
            return false;
        }
    }
    return true;
}

bool enhanceWaveletComponents(float2* components, int width, int height,
                              const PhaseEnhancementOptions& options,
                              SwtWorkspace& swt, DtcwtWorkspace& dtcwt,
                              cudaStream_t stream, std::string* error)
{
    // Legacy Swt stage hosts two mutually exclusive wavelet methods.
    if (hasActiveDtcwt(options)) {
        return filterPhaseFrequencies(dtcwt, components, width, height, options, stream, error);
    }
    if (!hasActiveSwt(options)) {
        return true;
    }
    const int noiseWindow = options.swtNoiseEstimation == SwtNoiseEstimation::SlidingWindow
        ? options.swtNoiseWindowSize : 0;
    if (!swt.initialize(width, height, options.swtLevels, error, noiseWindow, options.swtWavelet)) {
        return false;
    }
    if (options.swtJointFrequencies) {
        // Joint shrinkage needs all six channels in one call.
        return swt.filter(components, options, stream, error, kFrequencyCount);
    }
    const std::size_t pixels = static_cast<std::size_t>(width) * height;
    for (int frequency = 0; frequency < kFrequencyCount; ++frequency) {
        if (!swt.filter(components + frequency * pixels, options, stream, error)) {
            return false;
        }
    }
    return true;
}

// Each enabled stage consumes the previous stage's amplitude-bearing C/S.
// Normalization/restoration belongs to that stage; recover phase only once.
bool enhancePhaseComponents(float2* components, float* phases, int width, int height,
    const PhaseEnhancementOptions& options, SwtWorkspace& swt, TvWorkspace& tv,
    ComplexBm3dWorkspace& bm3d, ComplexWffWorkspace& wff, cudaStream_t stream, std::string* error,
    DtcwtWorkspace* dtcwt = nullptr)
{
    if (!validatePhaseEnhancement(options, error)) {
        return false;
    }
    const std::size_t pixels = static_cast<std::size_t>(width) * height;
    DtcwtWorkspace fallbackDtcwt;
    if (pixels > 1) {
        for (const auto stage : options.order) {
            switch (stage) {
            case PhaseEnhancementStage::Swt:
                if (!enhanceWaveletComponents(components, width, height, options, swt,
                        dtcwt ? *dtcwt : fallbackDtcwt, stream, error)) {
                    return false;
                }
                break;
            case PhaseEnhancementStage::Tv:
                if (hasActiveTv(options)
                    && !filterPhaseFrequencies(tv, components, width, height, options, stream, error)) {
                    return false;
                }
                break;
            case PhaseEnhancementStage::Bm3d:
                if (hasActiveBm3d(options)
                    && !filterPhaseFrequencies(bm3d, components, width, height, options, stream, error)) {
                    return false;
                }
                break;
            case PhaseEnhancementStage::Wff:
                if (hasActiveWff(options)
                    && !filterPhaseFrequencies(wff, components, width, height, options, stream, error)) {
                    return false;
                }
                break;
            }
        }
    }
    const std::size_t count = kFrequencyCount * pixels;
    const int blocks = static_cast<int>((count + kThreadCount - 1) / kThreadCount);
    phaseComponentsToWrappedPhaseKernel<<<blocks, kThreadCount, 0, stream>>>(components, count, phases);
    return checkCuda(cudaGetLastError(), "recover wrapped phase after ordered C/S pipeline", error);
}

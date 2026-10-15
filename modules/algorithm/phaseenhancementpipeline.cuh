// All stages share the same amplitude-bearing C/S buffer. Each stage sees
// the previous stage's output; normalization/restoration belongs to that stage.
bool enhancePhaseComponents(float2* components, float* phases, int width, int height,
    const PhaseEnhancementOptions& options, SwtWorkspace& swt, TvWorkspace& tv,
    ComplexBm3dWorkspace& bm3d, ComplexWffWorkspace& wff, cudaStream_t stream, std::string* error)
{
    if (!validatePhaseEnhancement(options, error)) return false;
    const std::size_t pixels = static_cast<std::size_t>(width) * height;
    if (pixels > 1) for (const auto stage : options.order) {
        switch (stage) {
        case PhaseEnhancementStage::Swt:
            if (hasActiveSwt(options)) {
                const int window = options.swtNoiseEstimation == SwtNoiseEstimation::SlidingWindow ? options.swtNoiseWindowSize : 0;
                if (!swt.initialize(width, height, options.swtLevels, error, window, options.swtWavelet)) return false;
                if (options.swtJointFrequencies) {
                    if (!swt.filter(components, options, stream, error, kFrequencyCount)) return false;
                } else for (int f = 0; f < kFrequencyCount; ++f)
                    if (!swt.filter(components + f * pixels, options, stream, error)) return false;
            }
            break;
        case PhaseEnhancementStage::Tv:
            if (hasActiveTv(options)) for (int f = 0; f < kFrequencyCount; ++f)
                if (!tv.filter(components + f * pixels, width, height, options, stream, error)) return false;
            break;
        case PhaseEnhancementStage::Bm3d:
            if (hasActiveBm3d(options)) for (int f = 0; f < kFrequencyCount; ++f)
                if (!bm3d.filter(components + f * pixels, width, height, options, stream, error)) return false;
            break;
        case PhaseEnhancementStage::Wff:
            if (hasActiveWff(options)) for (int f = 0; f < kFrequencyCount; ++f)
                if (!wff.filter(components + f * pixels, width, height, options, stream, error)) return false;
            break;
        }
    }
    const std::size_t count = kFrequencyCount * pixels;
    const int blocks = static_cast<int>((count + kThreadCount - 1) / kThreadCount);
    phaseComponentsToWrappedPhaseKernel<<<blocks, kThreadCount, 0, stream>>>(components, count, phases);
    return checkCuda(cudaGetLastError(), "recover wrapped phase after ordered C/S pipeline", error);
}

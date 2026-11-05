#ifndef PHASEENHANCEMENT_H
#define PHASEENHANCEMENT_H

#include <array>
#include <cmath>
#include <string>
#include <vector>

constexpr double kMaximumSwtThresholdMultiplier = 10000.0;
constexpr double kMaximumSwtLayerWeight = 100.0;
constexpr int kMaximumSwtLevels = 5;
constexpr int kMinimumSwtNoiseWindowSize = 3;
constexpr int kMaximumSwtNoiseWindowSize = 31;
constexpr double kMaximumTvStrength = 10000.0;
constexpr int kMaximumTvIterations = 2000;
// Forward differences on a unit-spaced 2D grid have ||D||^2 <= 8.
// With tau=sigma, 0.35 leaves a margin below 1/sqrt(8).
constexpr double kMaximumTvStep = 0.35;

enum class FringeOrientation { Vertical, Horizontal };
enum class SwtNoiseEstimation { Global = 0, SlidingWindow = 1 };
enum class SwtInputSource { RawComponents = 0, NormalizedComponents = 1 };
enum class WaveletMethod { Swt = 0, Dtcwt = 1 };
enum class DtcwtFilterBank { NearSymA_QshiftA = 0, NearSymA_QshiftB = 1 };
constexpr int kMaximumDtcwtLevels = 6;
struct DtcwtOptions
{
    int levels = 5;
    SwtInputSource inputSource = SwtInputSource::NormalizedComponents;
    DtcwtFilterBank filterBank = DtcwtFilterBank::NearSymA_QshiftA;
    double strength = 1.5;
    bool automaticNoise = true;
    // Sigma is in the wavelet coefficient domain, per real component.
    double noiseSigma = 0.03, noiseFloor = 0.0;
    std::array<double, kMaximumDtcwtLevels> layerWeights{{1, .5, .25, .125, .0625, .03125}};
};
inline const char* dtcwtFilterBankName(DtcwtFilterBank bank)
{
    return bank == DtcwtFilterBank::NearSymA_QshiftA ? "near_sym_a / qshift_a"
        : bank == DtcwtFilterBank::NearSymA_QshiftB ? "near_sym_a / qshift_b" : "unknown";
}
enum class TvInputSource { RawComponents = 0, NormalizedComponents = 1 };
enum class ComplexInputSource { RawComponents = 0, NormalizedComponents = 1 };
enum class PhaseEnhancementStage { Swt = 0, Tv = 1, Bm3d = 2, Wff = 3 };
constexpr double kPhaseFilterPi = 3.14159265358979323846;

struct ComplexBm3dOptions
{
    ComplexInputSource inputSource = ComplexInputSource::NormalizedComponents;
    bool automaticNoise = false;
    double noiseSigma = 0.03; // Standard deviation of EACH real C/S component.
    double noiseFloor = 0.0;
    int blockSize = 8; // 4 or 8, orthonormal spatial/group DCT variant.
    int blockStep = 3;
    int searchStep = 3;
    int searchWindow = 39;
    int maxGroupSizeHard = 16;
    int maxGroupSizeWiener = 32;
    double hardThreshold = 2.7;
    double prefilterThreshold = 2.0;
    double matchThresholdHardFactor = 4.0; // MSE / (2*sigma^2).
    double matchThresholdWienerFactor = 1.0;
    double kaiserBeta = 2.0;
};

struct ComplexFrequencyBand
{
    double xMin = -kPhaseFilterPi, xMax = kPhaseFilterPi;
    double yMin = -kPhaseFilterPi, yMax = kPhaseFilterPi;
};

struct ComplexWffOptions
{
    ComplexInputSource inputSource = ComplexInputSource::NormalizedComponents;
    bool automaticNoise = false;
    double noiseSigma = 0.03;
    double noiseFloor = 0.0;
    double sigmaX = 4.0, sigmaY = 4.0, truncate = 3.0;
    int windowStep = 4, fftSize = 64, batchWindows = 128;
    double thresholdFactor = 2.5; // Threshold = factor * sqrt(2) * sigma.
    bool removeLocalMean = true, preserveDc = true, restrictFrequencies = false;
    std::vector<ComplexFrequencyBand> bands{{}}; // Union; no conjugate mirroring.
};
enum class SwtWavelet { Db2 = 0, Db4, Db6, Db8, Sym2, Sym4, Sym6, Sym8 };

inline int swtFilterLength(SwtWavelet wavelet)
{
    switch (wavelet) {
    case SwtWavelet::Db2: case SwtWavelet::Sym2: return 4;
    case SwtWavelet::Db4: case SwtWavelet::Sym4: return 8;
    case SwtWavelet::Db6: case SwtWavelet::Sym6: return 12;
    case SwtWavelet::Db8: case SwtWavelet::Sym8: return 16;
    }
    return 0;
}

inline const char* swtWaveletName(SwtWavelet wavelet)
{
    switch (wavelet) {
    case SwtWavelet::Db2: return "db2";
    case SwtWavelet::Db4: return "db4";
    case SwtWavelet::Db6: return "db6";
    case SwtWavelet::Db8: return "db8";
    case SwtWavelet::Sym2: return "sym2";
    case SwtWavelet::Sym4: return "sym4";
    case SwtWavelet::Sym6: return "sym6";
    case SwtWavelet::Sym8: return "sym8";
    }
    return "unknown";
}
enum class AbsolutePhaseFilterMethod { Gaussian = 1, Plane5x5 = 2, Quadratic5x5 = 3, GaussianFillBm3d = 4 };

struct AbsolutePhaseBm3dOptions
{
    double noiseSigma = 0.1; // Decoded projector pixels, not spatial pixels.
    int blockSize = 8;
    int searchWindow = 39;
    int blockStep = 3; // Both reference and candidate lattice spacing.
    int maxGroupSize = 32; // Hard stage caps this at 16, Wiener stage at 32.
    double hardThreshold = 2.7;
    double matchThresholdHardFactor = 4.0; // MSE limit = factor * noiseSigma^2.
    double matchThresholdWienerFactor = 1.0;
};

struct PhaseEnhancementOptions
{
    // Every enabled stage consumes the previous stage's C/S; recover phase once.
    std::array<PhaseEnhancementStage, 4> order{{PhaseEnhancementStage::Swt,
        PhaseEnhancementStage::Tv, PhaseEnhancementStage::Bm3d, PhaseEnhancementStage::Wff}};
    bool enableSwt = false; // Legacy name: enables the mutually exclusive wavelet stage.
    WaveletMethod waveletMethod = WaveletMethod::Swt;
    DtcwtOptions dtcwt;
    bool swtJointFrequencies = false; // Shared noise-whitened shrinkage of three C/S pairs.
    int swtLevels = 3;
    SwtInputSource swtInputSource = SwtInputSource::RawComponents;
    SwtWavelet swtWavelet = SwtWavelet::Sym4;
    double swtStrength = 1.5;
    std::array<double, kMaximumSwtLevels> swtLayerWeights{{
        1.0, 0.5, 0.25, 0.125, 0.0625}};
    SwtNoiseEstimation swtNoiseEstimation = SwtNoiseEstimation::Global;
    int swtNoiseWindowSize = 15; // Odd HH coefficient window, in SWT pixels.
    bool enableTv = false;
    TvInputSource tvInputSource = TvInputSource::NormalizedComponents;
    double tvStrength = 0.02; // Lambda, in the selected C/S domain (not radians).
    int tvIterations = 100; // Fixed PDHG iterations; no per-iteration host synchronization.
    double tvStep = 0.25; // Equal primal/dual steps, theta=1.
    bool enableBm3d = false, enableWff = false;
    ComplexBm3dOptions bm3d;
    ComplexWffOptions wff;
};

inline bool hasActiveTv(const PhaseEnhancementOptions& options)
{
    return options.enableTv && static_cast<float>(options.tvStrength) > 0.0F;
}

inline bool hasPhaseEnhancement(const PhaseEnhancementOptions& options)
{
    // Only pre-unwrapping stages need the raw C/S and wrapped-phase buffers.
    return options.enableSwt || hasActiveTv(options)
        || (options.enableBm3d && (options.bm3d.automaticNoise || options.bm3d.noiseSigma > 0))
        || (options.enableWff && (options.wff.restrictFrequencies
            || (options.wff.thresholdFactor > 0 && (options.wff.automaticNoise || options.wff.noiseSigma > 0))));
}

inline bool hasActiveSwt(const PhaseEnhancementOptions& options)
{
    if (!options.enableSwt || options.waveletMethod != WaveletMethod::Swt || options.swtStrength <= 0) return false;
    for (int j = 0; j < options.swtLevels && j < kMaximumSwtLevels; ++j)
        if (options.swtLayerWeights[j] > 0) return true;
    return false;
}
inline bool hasActiveBm3d(const PhaseEnhancementOptions& options)
{ return options.enableBm3d && (options.bm3d.automaticNoise || options.bm3d.noiseSigma > 0); }
inline bool hasActiveDtcwt(const PhaseEnhancementOptions& options)
{
    if (!options.enableSwt || options.waveletMethod != WaveletMethod::Dtcwt || options.dtcwt.strength <= 0) return false;
    for (int j = 0; j < options.dtcwt.levels && j < kMaximumDtcwtLevels; ++j)
        if (options.dtcwt.layerWeights[j] > 0) return true;
    return false;
}
inline bool hasActiveWff(const PhaseEnhancementOptions& options)
{ return options.enableWff && (options.wff.restrictFrequencies || (options.wff.thresholdFactor > 0
    && (options.wff.automaticNoise || options.wff.noiseSigma > 0))); }

inline bool validatePhaseEnhancement(const PhaseEnhancementOptions& options,
                                     std::string* error)
{
    const auto fail = [error](const char* message) {
        if (error) *error = message;
        return false;
    };
    unsigned stageMask = 0;
    for (const auto stage : options.order) {
        const int index = static_cast<int>(stage);
        if (index < 0 || index >= 4 || (stageMask & (1U << index)))
            return fail("Enhancement order must contain SWT, TV, BM3D and WFF exactly once.");
        stageMask |= 1U << index;
    }
    if (options.waveletMethod != WaveletMethod::Swt && options.waveletMethod != WaveletMethod::Dtcwt)
        return fail("Unsupported wavelet method.");
    if (options.enableSwt && options.waveletMethod == WaveletMethod::Dtcwt) {
        const auto& d = options.dtcwt;
        if (d.inputSource != SwtInputSource::RawComponents && d.inputSource != SwtInputSource::NormalizedComponents)
            return fail("Unsupported DTCWT input source.");
        if (d.filterBank != DtcwtFilterBank::NearSymA_QshiftA && d.filterBank != DtcwtFilterBank::NearSymA_QshiftB)
            return fail("Unsupported DTCWT filter bank.");
        if (d.levels < 1 || d.levels > kMaximumDtcwtLevels || !std::isfinite(d.strength)
            || d.strength < 0 || d.strength > kMaximumSwtThresholdMultiplier)
            return fail("DTCWT levels must be in [1,6], strength in [0,10000].");
        for (double v : {d.noiseSigma, d.noiseFloor})
            if (!std::isfinite(v) || v < 0 || v > 10000) return fail("Invalid DTCWT coefficient noise sigma.");
        for (int j = 0; j < d.levels; ++j)
            if (!std::isfinite(d.layerWeights[j]) || d.layerWeights[j] < 0 || d.layerWeights[j] > kMaximumSwtLayerWeight)
                return fail("DTCWT layer weights must be finite and in [0,100].");
    }
    if (options.enableSwt && options.waveletMethod == WaveletMethod::Swt) {
        if (options.swtInputSource != SwtInputSource::RawComponents
            && options.swtInputSource != SwtInputSource::NormalizedComponents)
            return fail("Unsupported SWT C/S input source.");
        if (swtFilterLength(options.swtWavelet) == 0)
            return fail("Unsupported SWT wavelet basis.");
        if (options.swtLevels < 1 || options.swtLevels > kMaximumSwtLevels
            || !std::isfinite(options.swtStrength)
            || options.swtStrength < 0.0 || options.swtStrength > kMaximumSwtThresholdMultiplier) {
            return fail("SWT levels must be in [1, 5] and strength must be finite and in [0, 10000].");
        }
        if (options.swtNoiseEstimation != SwtNoiseEstimation::Global
            && options.swtNoiseEstimation != SwtNoiseEstimation::SlidingWindow)
            return fail("Unsupported SWT noise estimation method.");
        if (options.swtNoiseEstimation == SwtNoiseEstimation::SlidingWindow
            && (options.swtNoiseWindowSize < kMinimumSwtNoiseWindowSize
                || options.swtNoiseWindowSize > kMaximumSwtNoiseWindowSize
                || options.swtNoiseWindowSize % 2 == 0))
            return fail("SWT noise window size must be odd and in [3, 31].");
        for (int j = 0; j < options.swtLevels; ++j) {
            if (!std::isfinite(options.swtLayerWeights[j])
                || options.swtLayerWeights[j] < 0.0
                || options.swtLayerWeights[j] > kMaximumSwtLayerWeight) {
                return fail("Active SWT layer weights must be finite and in [0, 100].");
            }
        }
    }
    if (options.enableTv) {
        if (options.tvInputSource != TvInputSource::RawComponents
            && options.tvInputSource != TvInputSource::NormalizedComponents)
            return fail("Unsupported TV C/S input source.");
        if (!std::isfinite(options.tvStrength) || options.tvStrength < 0.0
            || options.tvStrength > kMaximumTvStrength)
            return fail("TV strength must be finite and in [0, 10000].");
        if (options.tvIterations < 1 || options.tvIterations > kMaximumTvIterations)
            return fail("TV iterations must be in [1, 2000].");
        if (!std::isfinite(options.tvStep) || options.tvStep <= 0.0
            || options.tvStep > kMaximumTvStep
            || static_cast<float>(options.tvStep) == 0.0F)
            return fail("TV primal/dual step must be finite and in (0, 0.35].");
    }
    const auto validSource = [](ComplexInputSource s) {
        return s == ComplexInputSource::RawComponents || s == ComplexInputSource::NormalizedComponents;
    };
    const auto bounded = [](double v, double lo, double hi) {
        return std::isfinite(v) && v >= lo && v <= hi;
    };
    if (options.enableBm3d) {
        const auto& b = options.bm3d;
        if (!validSource(b.inputSource) || !bounded(b.noiseSigma, 0, 10000) || !bounded(b.noiseFloor, 0, 10000))
            return fail("Invalid complex BM3D input source or noise sigma.");
        const auto powerOfTwo = [](int n, int maximum) { return n >= 1 && n <= maximum && !(n & (n - 1)); };
        if ((b.blockSize != 4 && b.blockSize != 8) || b.blockStep < 1 || b.blockStep > b.blockSize
            || b.searchStep < 1 || b.searchStep > 8 || b.searchWindow < b.blockSize
            || b.searchWindow > 63 || b.searchWindow % 2 == 0
            || !powerOfTwo(b.maxGroupSizeHard, 16) || !powerOfTwo(b.maxGroupSizeWiener, 32))
            return fail("BM3D requires block 4/8, reference step<=block, search step 1..8, odd window<=63, and power-of-two groups.");
        if (!bounded(b.hardThreshold, 0, 20) || !bounded(b.prefilterThreshold, 0, 20)
            || !bounded(b.matchThresholdHardFactor, 0, 1000) || !bounded(b.matchThresholdWienerFactor, 0, 1000)
            || !bounded(b.kaiserBeta, 0, 12)) return fail("Invalid complex BM3D threshold or Kaiser beta.");
    }
    if (options.enableWff) {
        const auto& w = options.wff;
        if (!validSource(w.inputSource) || !bounded(w.noiseSigma, 0, 10000) || !bounded(w.noiseFloor, 0, 10000)
            || !bounded(w.thresholdFactor, 0, 100)) return fail("Invalid complex WFF input source or noise threshold.");
        if (!bounded(w.sigmaX, 0.25, 32) || !bounded(w.sigmaY, 0.25, 32) || !bounded(w.truncate, 1, 5))
            return fail("WFF sigma X/Y must be in [0.25,32], truncation in [1,5].");
        const int kw = 2 * static_cast<int>(std::ceil(w.sigmaX * w.truncate)) + 1;
        const int kh = 2 * static_cast<int>(std::ceil(w.sigmaY * w.truncate)) + 1;
        if ((w.fftSize != 16 && w.fftSize != 32 && w.fftSize != 64 && w.fftSize != 128 && w.fftSize != 256)
            || w.fftSize < kw || w.fftSize < kh || w.windowStep < 1 || w.windowStep > kw
            || w.windowStep > kh || w.batchWindows < 1 || w.batchWindows > 512)
            return fail("WFF FFT must be 16/32/64/128/256 and cover the window; hop must cover pixels; batch must be 1..512.");
        if (w.restrictFrequencies) {
            if (w.bands.empty() || w.bands.size() > 8) return fail("WFF needs 1..8 frequency bands when restriction is enabled.");
            for (const auto& band : w.bands)
                if (!bounded(band.xMin, -kPhaseFilterPi, kPhaseFilterPi) || !bounded(band.xMax, -kPhaseFilterPi, kPhaseFilterPi)
                    || !bounded(band.yMin, -kPhaseFilterPi, kPhaseFilterPi) || !bounded(band.yMax, -kPhaseFilterPi, kPhaseFilterPi)
                    || band.xMin > band.xMax || band.yMin > band.yMax)
                    return fail("WFF frequency bounds must be ordered within [-pi,pi] rad/pixel.");
        }
    }
    return true;
}

#endif

#include "threefrequencyfourstepcuda_p.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace cuda = three_frequency_four_step_cuda;
constexpr double twoPi = 6.2831853071795864769;
void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
cuda::ProjectorCoordinateOutput compute(cuda::Context* context, const std::vector<float>& input,
                                      const std::array<cuda::ImageRegion, 2>& regions,
                                      const cuda::MatchParameters& options) {
    cuda::ProjectorCoordinateOutput output; std::string error;
    require(cuda::computeProjectorCoordinateMaps(context, regions,
        reinterpret_cast<const std::uint8_t*>(input.data()), sizeof(float), options, &output, &error), error);
    return output;
}
int main(int argc, char** argv) {
    auto* context = cuda::createContext();
    try {
        require(context != nullptr, "create context");
        const std::array<cuda::ImageRegion, 2> regions{{{3, 4, 11, 7}, {5, 6, 8, 6}}};
        cuda::MatchParameters options; options.useWrappedPhases = true; options.useDualPhase = true;
        options.enableHeterodyneResidualRejection = {{false, false}};
        options.rejectInconsistentMiddleFrequencyOrder = {{false, false}};
        std::vector<float> input;
        for (int side = 0; side < 2; ++side) for (int direction = 0; direction < 2; ++direction)
            for (int f = 0; f < 3; ++f) for (int i = 0; i < regions[side].width * regions[side].height; ++i) {
                const double coordinate = 6 + 0.03 * (i % regions[side].width) + 0.02 * direction;
                const double phase = std::fmod(twoPi * coordinate / options.fringePeriods[direction][f]
                                              + 0.09 * std::sin(i * 1.7 + f + direction), twoPi);
                input.push_back(float(phase));
            }
        const auto baseline = compute(context, input, regions, options);
        std::size_t offset = 0;
        for (int side = 0; side < 2; ++side) for (int direction = 0; direction < 2; ++direction)
            for (int f = 0; f < 3; ++f) {
                const auto& phases = baseline.wrappedPhaseMaps[side][direction][f];
                require(std::memcmp(phases.data(), input.data() + offset, phases.size() * sizeof(float)) == 0, "TIFF disabled exact bypass");
                offset += phases.size();
            }
        options.phaseEnhancement.enableTv = true; options.phaseEnhancement.tvStrength = 0;
        const auto zero = compute(context, input, regions, options);
        for (int side = 0; side < 2; ++side) for (int direction = 0; direction < 2; ++direction)
            for (int f = 0; f < 3; ++f)
                require(zero.wrappedPhaseMaps[side][direction][f] == baseline.wrappedPhaseMaps[side][direction][f], "TIFF zero lambda exact bypass");
        options.phaseEnhancement.tvStrength = 0.04;
        // The API must force unit-domain TV for TIFF, even if a caller requests raw C/S.
        options.phaseEnhancement.tvInputSource = TvInputSource::RawComponents;
        const auto tv = compute(context, input, regions, options);
        bool changed = false;
        for (int side = 0; side < 2; ++side) for (int direction = 0; direction < 2; ++direction)
            for (int f = 0; f < 3; ++f) {
                const auto& phases = tv.wrappedPhaseMaps[side][direction][f];
                require(phases.size() == std::size_t(regions[side].width) * regions[side].height, "unequal camera sizes");
                for (std::size_t i = 0; i < phases.size(); ++i) {
                    require(std::isfinite(phases[i]) && phases[i] >= 0 && phases[i] < twoPi, "TV TIFF phase range");
                    double angle = std::atan2(tv.sineComponentMaps[side][direction][f][i], tv.cosineComponentMaps[side][direction][f][i]);
                    if (angle < 0) angle += twoPi;
                    require(std::abs(angle - phases[i]) < 1e-6, "diagnostics C/S and phase differ");
                    changed |= std::abs(phases[i] - baseline.wrappedPhaseMaps[side][direction][f][i]) > 1e-5;
                }
            }
        require(changed, "TV-only TIFF did not run");
        cuda::Calibration calibration;
        for (int side = 0; side < 2; ++side) {
            calibration.intrinsics[side].fx = calibration.intrinsics[side].fy = 100;
            calibration.rectificationH[side] = {{100, 0, 0, 0, 100, 0, 0, 0, 1}};
            calibration.inverseRectificationH[side] = {{0.01, 0, 0, 0, 0.01, 0, 0, 0, 1}};
        }
        calibration.rectifiedFocalLengthX = calibration.rectifiedFocalLengthY = 100;
        calibration.focalLengthTimesBaseline = 100;
        calibration.reprojectionQ[0] = calibration.reprojectionQ[5] = calibration.reprojectionQ[14] = 1;
        calibration.reprojectionQ[11] = 100;
        std::string runError;
        require(cuda::buildCoordinateLut(context, 14, 12, calibration, &runError), runError);
        cuda::Output reconstruction;
        require(cuda::run(context, regions, reinterpret_cast<const std::uint8_t*>(input.data()),
                          sizeof(float), options, &reconstruction, &runError), "TV-only reconstruction: " + runError);
        options.phaseEnhancement.enableSwt = true; options.phaseEnhancement.swtLevels = 2;
        options.phaseEnhancement.swtJointFrequencies = true;
        const auto combined = compute(context, input, regions, options);
        require(combined.directionCount == 2, "SWT + TV dual-direction output");
        require(cuda::run(context, regions, reinterpret_cast<const std::uint8_t*>(input.data()),
                          sizeof(float), options, &reconstruction, &runError), "SWT+TV reconstruction: " + runError);
        // Exercise DTCWT through both diagnostic maps and the reconstruction API.
        options.phaseEnhancement.waveletMethod=WaveletMethod::Dtcwt;
        options.phaseEnhancement.enableTv=false;
        options.phaseEnhancement.dtcwt.inputSource=SwtInputSource::RawComponents;
        options.phaseEnhancement.dtcwt.strength=0;
        const auto dtZero=compute(context,input,regions,options);
        for(int side=0;side<2;++side)for(int d=0;d<2;++d)for(int f=0;f<3;++f)
            require(dtZero.wrappedPhaseMaps[side][d][f]==baseline.wrappedPhaseMaps[side][d][f],"DTCWT TIFF exact bypass");
        options.phaseEnhancement.dtcwt.strength=1.5;
        const auto dt=compute(context,input,regions,options);bool dtChanged=false;
        for(int side=0;side<2;++side)for(int d=0;d<2;++d)for(int f=0;f<3;++f) {
            const auto& p=dt.wrappedPhaseMaps[side][d][f];
            for(std::size_t i=0;i<p.size();++i) {
                require(std::isfinite(p[i])&&p[i]>=0&&p[i]<twoPi,"DTCWT phase range");
                double angle=std::atan2(dt.sineComponentMaps[side][d][f][i],dt.cosineComponentMaps[side][d][f][i]);
                if(angle<0)angle+=twoPi;
                require(std::abs(angle-p[i])<1e-6,"DTCWT diagnostic C/S mismatch");
                dtChanged|=std::abs(p[i]-baseline.wrappedPhaseMaps[side][d][f][i])>1e-5;
            }
        }
        require(dtChanged,"DTCWT TIFF did not run");
        require(cuda::run(context,regions,reinterpret_cast<const std::uint8_t*>(input.data()),
            sizeof(float),options,&reconstruction,&runError),"DTCWT reconstruction: "+runError);
        options.phaseEnhancement.waveletMethod=WaveletMethod::Swt;
        std::cout<<"PASS DTCWT imported-phase diagnostics, bypass, C/S and reconstruction\n";
        // Exercise every new module alone and two reordered combinations through TIFF APIs.
        options.phaseEnhancement.enableSwt = options.phaseEnhancement.enableTv = false;
        auto& enhancement = options.phaseEnhancement;
        enhancement.bm3d.blockSize=4; enhancement.bm3d.searchWindow=9;
        enhancement.bm3d.inputSource=ComplexInputSource::RawComponents;
        enhancement.wff.inputSource=ComplexInputSource::RawComponents;
        enhancement.wff.sigmaX=enhancement.wff.sigmaY=1; enhancement.wff.truncate=2;
        enhancement.wff.fftSize=16; enhancement.wff.batchWindows=7;
        for (int combination=0; combination<4; ++combination) {
            enhancement.enableBm3d = combination!=1; enhancement.enableWff = combination!=0;
            enhancement.enableSwt=enhancement.enableTv=combination>=2;
            if(combination==3) std::reverse(enhancement.order.begin(),enhancement.order.end());
            const auto result=compute(context,input,regions,options);
            bool anyChanged=false;
            for(int side=0;side<2;++side) for(int d=0;d<2;++d) for(int f=0;f<3;++f) {
                const auto& p=result.wrappedPhaseMaps[side][d][f];
                for(std::size_t i=0;i<p.size();++i) {
                    require(std::isfinite(p[i])&&p[i]>=0&&p[i]<twoPi,"complex TIFF phase range");
                    double a=std::atan2(result.sineComponentMaps[side][d][f][i],result.cosineComponentMaps[side][d][f][i]);
                    if(a<0)a+=twoPi;require(std::abs(a-p[i])<1e-6,"complex TIFF C/S phase mismatch");
                    anyChanged|=std::abs(p[i]-baseline.wrappedPhaseMaps[side][d][f][i])>1e-5;
                }
            }
            require(anyChanged,"complex TIFF filters did not execute");
            require(cuda::run(context,regions,reinterpret_cast<const std::uint8_t*>(input.data()),sizeof(float),options,&reconstruction,&runError),runError);
        }
        // Check 8-bit and 16-bit raw four-step diagnostic inputs, TV without SWT.
        options.useWrappedPhases = false; options.useDualPhase = false;
        options.phaseEnhancement.enableSwt = true;
        options.phaseEnhancement.tvInputSource = TvInputSource::NormalizedComponents;
        for (int bytes : {1, 2}) {
            const int planeCount = 12;
            const std::size_t count = std::size_t(planeCount) * (regions[0].width * regions[0].height + regions[1].width * regions[1].height);
            std::vector<std::uint8_t> raw(count * bytes);
            std::size_t sample = 0;
            for (int side = 0; side < 2; ++side) for (int f = 0; f < 3; ++f) for (int step = 0; step < 4; ++step)
                for (int i = 0; i < regions[side].width * regions[side].height; ++i) {
                    const double phase = twoPi * (6 + 0.03 * i) / options.fringePeriods[0][f] + 0.08 * std::sin(i * 1.7);
                    const auto value = static_cast<std::uint16_t>(std::lround((bytes == 1 ? 120 : 30000)
                        + (bytes == 1 ? 70 : 18000) * std::cos(phase + step * twoPi / 4)));
                    if (bytes == 1) raw[sample] = static_cast<std::uint8_t>(value);
                    else std::memcpy(raw.data() + sample * bytes, &value, sizeof(value));
                    ++sample;
                }
            cuda::ProjectorCoordinateOutput output; std::string error;
            require(cuda::computeProjectorCoordinateMaps(context, regions, raw.data(), bytes, options, &output, &error), error);
            require(output.wrappedPhaseMaps[0][0][0].size() == std::size_t(regions[0].width) * regions[0].height, "raw TV-only path");
            require(cuda::run(context, regions, raw.data(), bytes, options, &reconstruction, &runError), "raw TV-only reconstruction: " + runError);
            options.phaseEnhancement.waveletMethod=WaveletMethod::Dtcwt;
            require(cuda::computeProjectorCoordinateMaps(context,regions,raw.data(),bytes,options,&output,&error),error);
            require(cuda::run(context,regions,raw.data(),bytes,options,&reconstruction,&runError),"raw DTCWT pipeline: "+runError);
            options.phaseEnhancement.waveletMethod=WaveletMethod::Swt;
        }
        cuda::destroyContext(context); context = nullptr;
        const char* message = "PASS public CUDA API: TIFF bypass/TV/BM3D/WFF/all stages/reordered, unequal cameras, X/Y, 8/16-bit BMP all-stage diagnostics and reconstruction\n";
        std::fputs(message, stdout); std::fflush(stdout);
        if (argc > 1) {
            FILE* report = nullptr;
            require(fopen_s(&report, argv[1], "w") == 0 && report != nullptr, "open test report");
            std::fputs(message, report); std::fclose(report);
        }
        return 0;
    } catch (const std::exception& e) {
        if (context) cuda::destroyContext(context);
        std::cerr << "FAIL " << e.what() << '\n'; return 1;
    }
}

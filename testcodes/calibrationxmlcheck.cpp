// Checks a calibration XML against the exact loading path the application uses
// (loadCalibration in modules/algorithm/threefrequencyfourstepreconstructor.cpp):
// shapes, NaN/Inf, stereoRectify and the horizontal-stereo sanity guards, then
// optionally the Glass refraction block.
//
// Build from a Developer PowerShell, after .vscode/msvc-qt-env.cmd:
//
//   cl /nologo /std:c++17 /EHsc /MDd /I "D:\opencv\install\include" /Fe:calibrationxmlcheck.exe ^
//      calibrationxmlcheck.cpp /link /LIBPATH:"D:\opencv\install\x64\vc17\lib" opencv_world4100d.lib
//
// Usage:
//
//   calibrationxmlcheck.exe <calibration.xml> [height width]
//
// Exit code 0 means the current program can load the file.

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

int fail(const char* message)
{
    std::printf("FAIL  %s\n", message);
    return 1;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::printf("usage: calibrationxmlcheck <calibration.xml> [height width]\n");
        return 2;
    }
    const int height = argc > 2 ? std::atoi(argv[2]) : 2048;
    const int width = argc > 3 ? std::atoi(argv[3]) : 2448;
    const cv::Size imageSize(width, height);

    cv::FileStorage storage(argv[1], cv::FileStorage::READ);
    if (!storage.isOpened()) {
        return fail("cannot open the calibration file");
    }

    cv::Mat K1, D1, K2, D2, stereoR, stereoT;
    storage["K1"] >> K1;
    storage["D1"] >> D1;
    storage["K2"] >> K2;
    storage["D2"] >> D2;
    storage["R"] >> stereoR;
    storage["T"] >> stereoT;

    if (K1.rows != 3 || K1.cols != 3 || K2.rows != 3 || K2.cols != 3
        || D1.total() != 5 || D2.total() != 5
        || stereoR.rows != 3 || stereoR.cols != 3 || stereoT.total() != 3) {
        return fail("required K1/D1/K2/D2/R/T are missing or malformed");
    }

    K1.convertTo(K1, CV_64F);
    D1 = D1.reshape(1, 1);
    D1.convertTo(D1, CV_64F);
    K2.convertTo(K2, CV_64F);
    D2 = D2.reshape(1, 1);
    D2.convertTo(D2, CV_64F);
    stereoR.convertTo(stereoR, CV_64F);
    stereoT = stereoT.reshape(1, 3);
    stereoT.convertTo(stereoT, CV_64F);

    if (!cv::checkRange(K1) || !cv::checkRange(D1) || !cv::checkRange(K2)
        || !cv::checkRange(D2) || !cv::checkRange(stereoR)
        || !cv::checkRange(stereoT)) {
        return fail("calibration contains NaN or Inf");
    }

    cv::Mat R1, R2, P1, P2, Q;
    cv::stereoRectify(K1, D1, K2, D2, imageSize, stereoR, stereoT, R1, R2, P1, P2, Q,
                      cv::CALIB_ZERO_DISPARITY, -1.0, imageSize);

    const double rectifiedFocalX = P1.at<double>(0, 0);
    const double rectifiedFocalY = P1.at<double>(1, 1);
    const double focalTimesBaseline = std::abs(P2.at<double>(0, 3));
    if (!std::isfinite(rectifiedFocalX) || !std::isfinite(rectifiedFocalY)
        || !std::isfinite(focalTimesBaseline) || rectifiedFocalX <= 0.0
        || rectifiedFocalY <= 0.0 || focalTimesBaseline <= 0.0) {
        return fail("stereoRectify did not produce a usable horizontal stereo model");
    }

    std::printf("OK    imageSize=%dx%d  K1 fx=%.6f  K2 fx=%.6f\n",
                width, height, K1.at<double>(0, 0), K2.at<double>(0, 0));
    std::printf("      rectified f=(%.6f, %.6f)  fB=%.6f  baseline=%.6f\n",
                rectifiedFocalX, rectifiedFocalY, focalTimesBaseline,
                focalTimesBaseline / rectifiedFocalX);
    std::printf("      T=(%.9f, %.9f, %.9f)  |T|=%.6f\n",
                stereoT.at<double>(0), stereoT.at<double>(1), stereoT.at<double>(2),
                cv::norm(stereoT));

    cv::FileNode glass = storage["Glass"];
    if (glass.empty() || !glass.isMap()) {
        std::printf("      Glass: absent (pure pinhole file)\n");
        return 0;
    }

    const std::string model = glass["model"].string();
    const double refractiveIndex = glass["refractiveIndex"].real();
    const double thickness = glass["thickness"].real();
    const double referenceDepth = glass["referenceDepth"].real();
    const std::string source = glass["source"].string();
    cv::Mat normal1, normal2;
    glass["normal1"] >> normal1;
    glass["normal2"] >> normal2;

    std::printf("      Glass: model=%s n=%.6f d=%.6f source=%s referenceDepth=%.3f\n",
                model.c_str(), refractiveIndex, thickness, source.c_str(),
                referenceDepth);

    if (model == "refraction") {
        if (!(refractiveIndex > 1.0 && refractiveIndex <= 2.5)) {
            return fail("refractiveIndex outside (1, 2.5]");
        }
        if (!(thickness > 0.0)) {
            return fail("thickness must be positive");
        }
    }
    if (normal1.total() != 3 || normal2.total() != 3) {
        return fail("normal1/normal2 must hold three values");
    }
    std::printf("      normal1=(%.9f, %.9f, %.9f)\n",
                normal1.at<double>(0), normal1.at<double>(1), normal1.at<double>(2));
    std::printf("      normal2=(%.9f, %.9f, %.9f)\n",
                normal2.at<double>(0), normal2.at<double>(1), normal2.at<double>(2));

    // Both axes describe the same physical plate: normal2 must equal R * normal1,
    // and the axis must point towards the object (positive z component).
    const cv::Mat rotated = stereoR * normal1;
    double dot = 0.0;
    for (int index = 0; index < 3; ++index) {
        dot += rotated.at<double>(index) * normal2.at<double>(index);
    }
    dot /= cv::norm(rotated) * cv::norm(normal2);
    const double angleDegrees
        = std::acos(std::min(1.0, std::max(-1.0, dot))) * 180.0 / CV_PI;
    std::printf("      angle(normal2, R*normal1) = %.9f deg\n", angleDegrees);
    if (angleDegrees > 0.01) {
        return fail("the two plate axes are inconsistent with R");
    }
    if (normal1.at<double>(2) <= 0.0) {
        return fail("normal1 must point towards the object (positive z)");
    }
    return 0;
}

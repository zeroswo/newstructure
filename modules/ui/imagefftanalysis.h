#ifndef IMAGEFFTANALYSIS_H
#define IMAGEFFTANALYSIS_H

#include <opencv2/core.hpp>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace image_fft {
struct Options { bool removeMean = true; bool hannWindow = true; };
struct AxisSpectrum {
    std::vector<double> frequencies; // fftshift order, cycles per image pixel.
    std::vector<double> powers;      // Marginal power per frequency bin.
};
struct Result {
    int width = 0, height = 0;
    std::size_t finiteCount = 0;
    double removedMean = 0, windowPower = 0, referencePower = 0;
    AxisSpectrum x, y;
};

inline double hann(int index, int length)
{
    // A symmetric Hann window is all zero at length 2; use a rectangular
    // window on degenerate axes instead, preserving 1-row/column diagnostics.
    return length <= 2 ? 1.0 : 0.5 * (1.0 - std::cos(6.28318530717958647692 * index / (length - 1)));
}

inline Result analyze(const cv::Mat& input, Options options = {})
{
    if (input.empty() || input.channels() != 1)
        throw std::runtime_error("FFT requires a nonempty scalar image.");
    cv::Mat values;
    input.convertTo(values, CV_64F);
    Result result;
    result.width = values.cols; result.height = values.rows;
    std::vector<double> wx(values.cols, 1), wy(values.rows, 1);
    if (options.hannWindow) {
        for (int x = 0; x < values.cols; ++x) wx[x] = hann(x, values.cols);
        for (int y = 0; y < values.rows; ++y) wy[y] = hann(y, values.rows);
    }
    double weightSum = 0, weightedSum = 0;
    for (int y = 0; y < values.rows; ++y) {
        const double* row = values.ptr<double>(y);
        for (int x = 0; x < values.cols; ++x) {
            if (!std::isfinite(row[x])) continue;
            ++result.finiteCount;
            const double w = wx[x] * wy[y];
            weightSum += w; weightedSum += w * row[x];
            result.windowPower += w * w;
        }
    }
    if (result.finiteCount == 0 || weightSum <= 0 || result.windowPower <= 0)
        throw std::runtime_error("FFT region has no valid pixels with nonzero window weights.");
    result.removedMean = options.removeMean ? weightedSum / weightSum : 0;
    for (int y = 0; y < values.rows; ++y) {
        double* row = values.ptr<double>(y);
        for (int x = 0; x < values.cols; ++x)
            row[x] = std::isfinite(row[x]) ? (row[x] - result.removedMean) * wx[x] * wy[y] : 0;
    }
    cv::Mat spectrum;
    // No DFT_ROWS: this is one full 2D transform, without resizing or padding.
    cv::dft(values, spectrum, cv::DFT_COMPLEX_OUTPUT);
    const double scale = 1.0 / (result.windowPower * values.total());
    std::vector<double> xPower(values.cols, 0), yPower(values.rows, 0);
    for (int y = 0; y < values.rows; ++y) {
        const cv::Vec2d* row = spectrum.ptr<cv::Vec2d>(y);
        for (int x = 0; x < values.cols; ++x) {
            const double power = (row[x][0] * row[x][0] + row[x][1] * row[x][1]) * scale;
            if (!std::isfinite(power)) throw std::runtime_error("FFT power exceeds the numeric range.");
            xPower[x] += power; yPower[y] += power;
        }
    }
    const auto shift = [](const std::vector<double>& powers, AxisSpectrum* axis) {
        const int count = static_cast<int>(powers.size());
        axis->frequencies.resize(count); axis->powers.resize(count);
        for (int i = 0; i < count; ++i) {
            axis->frequencies[i] = double(i - count / 2) / count;
            axis->powers[i] = powers[(i + (count + 1) / 2) % count];
        }
    };
    shift(xPower, &result.x); shift(yPower, &result.y);
    for (double power : result.x.powers) result.referencePower = std::max(result.referencePower, power);
    for (double power : result.y.powers) result.referencePower = std::max(result.referencePower, power);
    return result;
}

inline double relativeDb(double power, double reference)
{
    return reference > 0 ? 10 * std::log10(std::max(1.0e-12, power / reference)) : -120;
}
} // namespace image_fft
#endif

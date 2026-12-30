#include "options.hpp"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <numeric>
#include <stdexcept>

#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

namespace {
using Clock = std::chrono::steady_clock;

double ms(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

double percentile(const std::vector<double>& sorted, double fraction) {
    const double pos = fraction * (sorted.size() - 1);
    const auto i = static_cast<size_t>(pos);
    const auto j = std::min(i + 1, sorted.size() - 1);
    return sorted[i] + (pos - i) * (sorted[j] - sorted[i]);
}

// Generate a centered RGGB8 mosaic outside the timer.
cv::Mat mosaic(const cv::Mat& frame, cv::Size size) {
    const int w = std::clamp(cvRound(frame.rows * (double(size.width) / size.height)), 1, frame.cols);
    const int h = std::clamp(cvRound(frame.cols * (double(size.height) / size.width)), 1, frame.rows);
    cv::Mat image, raw(size, CV_8U);
    cv::resize(frame(cv::Rect((frame.cols - w) / 2, (frame.rows - h) / 2, w, h)), image, size);
    for (int y = 0; y < image.rows; ++y) {
        const auto* p = image.ptr<cv::Vec3b>(y);
        auto* row = raw.ptr<uchar>(y);
        for (int x = 0; x < image.cols; ++x) row[x] = p[x][2 - (y & 1) - (x & 1)];
    }
    return raw;
}
}  // namespace

void benchmark(const Options& o) {
    armor27::Detector detector(o.mode);
    const bool simulate = !o.bayer.empty();
    constexpr int warmup = 8;
    cv::Mat frame, raw, converted;
    cv::VideoCapture cap(o.source.string());
    for (int i = 0; i < warmup && cap.read(frame); ++i) {
        if (simulate) {
            raw = mosaic(frame, o.bayer);
            cv::cvtColor(raw, converted, cv::COLOR_BayerRGGB2BGR);
            detector.detect(converted, o.color);
        } else {
            armor27::drawPlates(frame, detector.detect(frame, o.color));
        }
    }
    cap.release();
    detector.reset();
    cap.open(o.source.string());
    std::vector<double> times, combined;
    size_t boxes = 0, fitted = 0;
    cv::Size size;
    const auto started = Clock::now();
    while (cap.read(frame)) {
        size = simulate ? o.bayer : frame.size();
        if (simulate) raw = mosaic(frame, size);
        const auto before = Clock::now();
        if (simulate) cv::cvtColor(raw, converted, cv::COLOR_BayerRGGB2BGR);
        const auto tick = Clock::now();
        const auto plates = detector.detect(simulate ? converted : frame, o.color);
        const auto end = Clock::now();
        times.push_back(ms(tick, end));
        boxes += plates.size();
        for (const auto& plate : plates) fitted += plate.points.size() == 4;
        if (simulate) combined.push_back(ms(before, end));
        else armor27::drawPlates(frame, plates);
    }
    const auto elapsed = ms(started, Clock::now());
    if (times.empty()) throw std::runtime_error("No frames decoded");
    const auto n = times.size();
    const double mean = std::accumulate(times.begin(), times.end(), 0.0) / n;
    std::sort(times.begin(), times.end());
    std::cout << "{\n  \"source\": \"" << (simulate ? "simulated RGGB8 from video" : "video")
              << "\",\n  \"opencv\": \"" << CV_VERSION << "\",\n  \"opencv_threads\": " << cv::getNumThreads()
              << ",\n  \"resolution\": [" << size.width << ", " << size.height << "],\n  \"color\": \""
              << toString(o.color) << "\",\n  \"stabilized\": "
              << (o.mode == armor27::CornerMode::Stabilized ? "true" : "false")
              << ",\n  \"warmup_frames\": " << std::min<size_t>(warmup, n)
              << ",\n  \"n\": " << n << ",\n  \"total_boxes\": " << boxes
              << ",\n  \"four_point_fits\": " << fitted << ",\n  \"mean_detector_ms\": " << mean
              << ",\n  \"median_detector_ms\": " << percentile(times, 0.5)
              << ",\n  \"p95_detector_ms\": " << percentile(times, 0.95)
              << ",\n  \"detector_fps\": " << 1000 / mean;
    if (simulate) {
        const double total = std::accumulate(combined.begin(), combined.end(), 0.0) / n;
        std::sort(combined.begin(), combined.end());
        std::cout << ",\n  \"mean_conversion_ms\": " << total - mean
                  << ",\n  \"mean_combined_ms\": " << total
                  << ",\n  \"p95_combined_ms\": " << percentile(combined, 0.95)
                  << ",\n  \"combined_fps\": " << 1000 / total;
    } else {
        std::cout << ",\n  \"seconds\": " << elapsed / 1000
                  << ",\n  \"with_decode_and_drawing_fps\": " << 1000 * n / elapsed;
    }
    std::cout << "\n}\n";
}

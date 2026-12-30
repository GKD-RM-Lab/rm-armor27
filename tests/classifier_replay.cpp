#include "armor27/detector.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/videoio.hpp>

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::invalid_argument("Pass the red 3 video path");
        using Clock = std::chrono::steady_clock;
        armor27::Detector detector;
        const armor27::Classifier classifier;
        cv::VideoCapture video(argv[1]);
        cv::Mat frame;
        std::size_t frames = 0, unknown = 0;
        std::vector<double> times;
        while (video.read(frame)) {
            ++frames;
            for (const auto& expected : detector.detect(frame)) {
                // The dim reflection above the top LEDs must not win the fit.
                if (frames == 1 || frames == 784) {
                    const double top = frames == 1 ? 469.5 : 420.5;
                    if (expected.points.size() != 4 || std::abs(expected.points[0].y - top) > 1 ||
                        std::abs(expected.points[1].y - top) > 1)
                        throw std::runtime_error("Top LED centerline lost to reflection");
                }
                // Only time recognition using the original floating-point corners.
                const auto begin = Clock::now();
                const auto p = classifier.classify(frame, expected.box);
                const auto end = Clock::now();
                if (!p || p->label != expected.label || p->color != expected.color ||
                    p->box != expected.box || std::abs(p->score - expected.score) > 1e-5f)
                    throw std::runtime_error("Classifier mismatch on frame " + std::to_string(frames - 1));
                unknown += p->label == armor27::Label::Unknown;
                times.push_back(std::chrono::duration<double, std::milli>(end - begin).count());
            }
        }
        if (frames != 898 || times.size() != 1428 || unknown != 99)
            throw std::runtime_error("Unexpected sample, candidate or unknown count");
        const auto mean = std::accumulate(times.begin(), times.end(), 0.0) / times.size();
        std::sort(times.begin(), times.end());
        std::cout << "frames=" << frames << " panels=" << times.size() << " unknown=" << unknown
                  << " mean_ms=" << mean << " p95_ms=" << times[95 * times.size() / 100] << '\n';
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

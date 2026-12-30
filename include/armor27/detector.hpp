#pragma once

#include "armor27/classifier.hpp"

#include <vector>

namespace armor27 {

// Create one instance per worker and reuse it across frames. No temporal state.
class Detector {
public:
    Detector() = default;
    Detector(const Detector&) = delete;
    Detector& operator=(const Detector&) = delete;
    Detector(Detector&&) = default;
    Detector& operator=(Detector&&) = default;

    // Accepts nonempty CV_8UC3 BGR images, including strided views. Never modifies bgr.
    std::vector<Plate> detect(const cv::Mat& bgr, Color color = Color::Both);

private:
    cv::Mat mask_, closed_;
    Classifier classifier_;
};

void drawPlates(cv::Mat& bgr, const std::vector<Plate>& plates);

}  // namespace armor27

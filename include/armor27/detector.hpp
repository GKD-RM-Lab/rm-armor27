#pragma once

#include "armor27/classifier.hpp"

#include <list>
#include <vector>

namespace armor27 {

// Geometry-ready output. No inferred size class or camera calibration.
struct Armor {
    Color color;
    Label name;
    double confidence;  // Template similarity, not a calibrated probability.
    cv::Rect box;
    std::vector<cv::Point2f> points;  // Always TL, TR, BR, BL in input pixels.
    cv::Point2f center, center_norm;
    float fit_rms_px;
    int min_inliers;
};

// Create one instance per worker and reuse it across frames. No temporal state.
class Detector {
public:
    Detector() = default;
    Detector(const Detector&) = delete;
    Detector& operator=(const Detector&) = delete;
    Detector(Detector&&) = default;
    Detector& operator=(Detector&&) = default;

    // Accepts nonempty CV_8UC3 BGR images, including strided views. Never modifies bgr.
    std::vector<Plate> detect(const cv::Mat& bgr, Color color = Color::Both,
                              bool fitCorners = true);

    // Run the detector once, returning only plates with four measured corners.
    std::list<Armor> detectArmors(const cv::Mat& bgr, Color color = Color::Both);

private:
    cv::Mat mask_, closed_;
    Classifier classifier_;
};

// Fit the LED rim on a detected/classified plate. Does not use the glyph label.
// On failure clears points and fit diagnostics. Never substitutes box.
bool fitRimCorners(const cv::Mat& bgr, Plate& plate);

void drawPlates(cv::Mat& bgr, const std::vector<Plate>& plates);

}  // namespace armor27

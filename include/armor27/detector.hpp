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

// Apply once per consecutive frame, including empty frames. The input is the
// result of detect() in single-frame mode or a batch of fitRimCorners() calls.
class CornerStabilizer {
public:
    void update(std::vector<Plate>& plates, cv::Size imageSize);
    void reset() { previous_.clear(); }

private:
    struct Track {
        Color color;
        Label label;
        Corners measured, filtered;  // Center, two half-axes and perspective component.
        float rms;
        int inliers;
        std::array<cv::Point2f, 3> velocity{};
        bool matched = false;

        bool compatible(const Track& other) const;
        void follow(const Track& last);
    };
    std::vector<Track> previous_;
    cv::Size size_{};
};

enum class CornerMode { SingleFrame, Stabilized };

// Use one instance per ordered stream in Stabilized mode. SingleFrame has no
// temporal state and can also be used on unrelated images.
class Detector {
public:
    Detector() = default;
    explicit Detector(CornerMode mode) : mode_(mode) {}
    Detector(const Detector&) = delete;
    Detector& operator=(const Detector&) = delete;
    Detector(Detector&&) = default;
    Detector& operator=(Detector&&) = default;

    // Call after seeking, skipping frames or switching sources.
    void reset() { stabilizer_.reset(); }

    // Accepts nonempty CV_8UC3 BGR images, including strided views. Never modifies bgr.
    std::vector<Plate> detect(const cv::Mat& bgr, Color color = Color::Both,
                              bool fitCorners = true);

    // Run the detector once, returning only plates with four measured corners.
    std::list<Armor> detectArmors(const cv::Mat& bgr, Color color = Color::Both);

private:
    cv::Mat mask_, closed_;
    Classifier classifier_;
    CornerMode mode_ = CornerMode::SingleFrame;
    CornerStabilizer stabilizer_;
};

// Fit the LED rim on a detected/classified plate. Does not use the glyph label.
// On failure clears points and fit diagnostics. Never substitutes box.
bool fitRimCorners(const cv::Mat& bgr, Plate& plate);

void drawPlates(cv::Mat& bgr, const std::vector<Plate>& plates);

}  // namespace armor27

#pragma once

#include <array>
#include <optional>

#include <opencv2/core.hpp>

namespace armor27 {

enum class Color { Red, Blue, Both };
enum class Label { One, Three, Four, Sentry, Base, Outpost, Unknown };
using Corners = std::array<cv::Point2f, 4>;  // Top left, top right, bottom right, bottom left.

const char* toString(Color color);
const char* toString(Label label);

struct Plate {
    Color color;
    Label label;
    float score;  // Unrounded template similarity, not a probability.
    Corners box;  // Pixels in the coordinate system of the supplied image.

    std::optional<int> number() const noexcept;
};

// Reuse across frames. No full-frame search, mutable scratch buffers or temporal state.
class Classifier {
public:
    Classifier();

    // Nonempty CV_8UC3 BGR, including strided views. Invalid format/color throws
    // std::invalid_argument. A rejected candidate yields nullopt. A plausible
    // panel with an ambiguous glyph yields a Plate with Label::Unknown.
    // Supply one tight, upright crop including the colored LED rim.
    std::optional<Plate> classify(const cv::Mat& crop, Color color = Color::Both) const;

    // Supply the outer LED corners in image pixels, clockwise from the top left.
    // The returned box preserves the original subpixel coordinates.
    std::optional<Plate> classify(const cv::Mat& bgr, const Corners& box,
                                  Color color = Color::Both) const;

private:
    cv::Mat templates_, details_;
};

}  // namespace armor27

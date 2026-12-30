#pragma once

#include "armor27/classifier.hpp"

namespace armor27::detail {
// Extract the normalized glyph from an annotated panel, without classifying it.
cv::Mat referenceFeature(const cv::Mat& bgr, Color team, const Corners& box);
}  // namespace armor27::detail

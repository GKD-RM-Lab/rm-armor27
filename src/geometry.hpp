#pragma once

#include "armor27/classifier.hpp"

namespace armor27::detail {
inline bool validRim(const Corners& pts, cv::Size size) {
    for (int i = 0; i < 4; ++i) {
        auto p = pts[i], u = pts[(i + 1) % 4] - p, v = pts[(i + 2) % 4] - pts[(i + 1) % 4];
        if (!(p.x >= 0 && p.x <= size.width - 1 && p.y >= 0 && p.y <= size.height - 1 &&
              u.dot(u) >= 100 && u.cross(v) > 0.4 * cv::norm(u) * cv::norm(v))) return false;
    }
    return pts[0].x + pts[3].x < pts[1].x + pts[2].x &&
           pts[0].y + pts[1].y < pts[2].y + pts[3].y;
}
}  // namespace armor27::detail

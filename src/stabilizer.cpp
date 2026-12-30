#include "armor27/detector.hpp"
#include "geometry.hpp"

#include <algorithm>
#include <cmath>

namespace armor27 {
namespace {
using Point = cv::Point2f;

float length(Point p) { return std::sqrt(p.dot(p)); }
float unit(float v) { return std::clamp(v, 0.f, 1.f); }
Point mix(Point a, Point b, float t) { return a + (b - a) * t; }

// An invertible decomposition of a quadrilateral. The last term describes
// disagreement between the diagonal midpoints. Never force a parallelogram.
Corners decompose(const std::vector<Point>& p) {
    return {{(p[0] + p[1] + p[2] + p[3]) * .25f,
             (p[1] + p[2] - p[0] - p[3]) * .25f,
             (p[2] + p[3] - p[0] - p[1]) * .25f,
             (p[0] + p[2] - p[1] - p[3]) * .25f}};
}

Corners compose(const Corners& q) {
    const auto& [c, x, y, d] = q;
    return {{c - x - y + d, c + x - y - d, c + x + y + d, c - x + y - d}};
}
}  // namespace

bool CornerStabilizer::Track::compatible(const Track& other) const {
    if (color != other.color || label != other.label) return false;
    const auto& a = measured;
    const auto& b = other.measured;
    const float h = std::max(length(a[2]), length(b[2]));
    const float w = std::max(length(a[1]), length(b[1]));
    // Both axes are half lengths. Also reject abrupt changes of orientation.
    return length(a[0] - b[0]) < 1.44f * h && length(a[2] - b[2]) < .25f * h &&
           length(a[1] - b[1]) < .42f * w;
}

void CornerStabilizer::Track::follow(const Track& last) {
    // Normalize fit residuals to a nominal 54 px high rim. Give more weight
    // to history when the line fit is noisy or has few supporting profiles.
    const float scale = std::clamp(length(measured[2]) / 27.f, .7f, 1.6f);
    const float residual = (rms + last.rms) * .5f / scale;
    const float noise = unit((residual - .25f) / .25f + (41 - .5f * (inliers + last.inliers)) * .08f);
    float motion = 0;
    for (int i = 0; i < 3; ++i)
        motion = std::max(motion, length(measured[i] - last.filtered[i]));
    const float rest = unit((.98f - motion / scale) / .46f);
    // A sudden jump of one endpoint changes the diagonal midpoints much
    // more than a coherent turn does. Dampen the axes without delaying translation.
    const float skewChange = length(measured[3] - last.measured[3]) / scale;
    const float skewNoise = .6f * unit((skewChange - 1.25f) / .65f);

    // Alpha-beta filters for translation and the two axes. Follow large
    // innovations promptly, suppress tiny reversals, and brake at rest.
    for (int i = 0; i < 3; ++i) {
        const auto delta = measured[i] - last.filtered[i];
        if (length(delta) < .12f && length(last.velocity[i]) < .18f) {
            filtered[i] = last.filtered[i];
            continue;
        }
        // Keep translation velocity at constant speed. Damping it every
        // frame leaves a persistent lag, even with perfect measurements.
        const auto prediction = last.velocity[i] * ((i == 0 ? 1.f : .967f) * (1 - rest));
        const auto innovation = delta - prediction;
        const float error = length(innovation) / (scale * (i == 0 ? 1.4f : 1.f));
        const float smooth = std::max(i == 0 ? 0.f : skewNoise, noise * noise * unit((3 - error) / 2.3f));
        const float alpha = (.99f - smooth * (i == 0 ? .56f : .69f)) * (1 - rest) + .20f * rest;
        float beta = last.matched ? (.8f - smooth * (i == 0 ? .60f : .67f)) * (1 - rest) + .05f * rest
                                  : .9f * alpha;
        if (i == 0 && length(innovation) > 3.5f * scale && rest < .1f) beta = 1;
        filtered[i] = last.filtered[i] + prediction + innovation * alpha;
        velocity[i] = prediction + innovation * beta;
    }

    // Reflections can move opposite corners in alternating directions. Average
    // only the perspective term over the pair, never the moving plate center.
    const auto pair = (measured[3] + last.measured[3]) * .5f;
    const float gain = last.matched ? .95f - .7f * std::max(noise, rest) : 1.f;
    const auto perspective = mix(last.filtered[3], pair, gain);
    filtered[3] = mix(measured[3], perspective, std::max(rest, unit((residual - .10f) / .20f)));
    if (rest > .8f && length(filtered[3] - last.filtered[3]) < .055f) filtered[3] = last.filtered[3];
    matched = true;
}

void CornerStabilizer::update(std::vector<Plate>& plates, cv::Size imageSize) {
    if (size_ != imageSize) reset();
    size_ = imageSize;
    std::vector<Track> current;
    std::vector<Plate*> fitted;
    for (auto& plate : plates) {
        if (plate.points.size() != 4) continue;
        const auto q = decompose(plate.points);
        current.push_back({plate.color, plate.label, q, q, plate.fit_rms_px, plate.min_inliers});
        fitted.push_back(&plate);
    }

    // Accept only one-to-one matches in consecutive frames, independent of
    // detection order. Never invent a fit or retain a track through a gap.
    std::vector<int> matches(current.size(), -1), uses(previous_.size());
    for (int i = 0; i < int(current.size()); ++i) {
        for (int j = 0; j < int(previous_.size()); ++j) {
            if (!current[i].compatible(previous_[j])) continue;
            ++uses[j];
            matches[i] = matches[i] == -1 ? j : -2;
        }
    }
    for (size_t i = 0; i < current.size(); ++i) {
        const int j = matches[i];
        if (j < 0 || uses[j] != 1) continue;
        auto candidate = current[i];
        candidate.follow(previous_[j]);
        const auto corners = compose(candidate.filtered);
        if (!detail::validRim(corners, imageSize)) continue;
        auto& plate = *fitted[i];
        // Drop history if any point would move over 10% of the measured height.
        float correction = 0;
        for (int k = 0; k < 4; ++k)
            correction = std::max(correction, length(corners[k] - plate.points[k]));
        if (correction > .2f * length(candidate.measured[2])) continue;
        current[i] = candidate;
        plate.points.assign(corners.begin(), corners.end());
        plate.center = candidate.filtered[0];
        plate.center_norm = {plate.center.x / imageSize.width, plate.center.y / imageSize.height};
    }
    previous_.swap(current);
}
}  // namespace armor27

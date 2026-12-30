#include "armor27/detector.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace armor27 {
namespace {
// The padded warp keeps both flanks of the LED peaks even when the detection
// box touches a bright center. All distances below are in this 64-pixel patch.
constexpr int kPad = 8, kCount = 48, kMinInliers = 22;
const Corners patch{{{8, 8}, {71, 8}, {71, 71}, {8, 71}}};

// Traverse each side clockwise. x is distance along the side and y is depth.
cv::Point2f local(int side, float x, float y) {
    switch (side) {
        case 0: return {8 + x, 8 + y};
        case 1: return {71 - y, 8 + x};
        case 2: return {71 - x, 71 - y};
        default: return {8 + y, 71 - x};
    }
}

struct Peak {
    float depth, strength;
};

// Keep competing peaks until the entire side is visible. The brightest one
// on a single profile can be a digit or a specular reflection.
// Non-adjacent local maxima in 15 bins, at most eight per profile.
struct Profile {
    std::array<Peak, 8> values;
    int size = 0;
    const Peak* begin() const { return values.data(); }
    const Peak* end() const { return begin() + size; }
};

// A single dim side gets a second pass. Average five neighboring profiles
// along the edge and only search close to the rim to avoid interior strokes.
template<bool weak>
void ridges(const cv::Mat& crop, int channel, int side, int x, Profile& peaks) {
    constexpr int radius = weak ? 7 : 5, pad = radius + 1;
    constexpr int last = pad + (weak ? 9 : 13);
    static_assert(pad <= kPad && last - pad + radius < 64);
    static_assert((last - radius) / 2 + 1 <= std::tuple_size_v<decltype(Profile::values)>);
    float light[last + radius + 1];
    int color[last + radius + 1];
    auto pos = cv::Point(local(side, float(x), -pad));
    const auto step = cv::Point(local(side, 0, 1) - local(side, 0, 0));
    for (int i = 0; i <= last + radius; ++i, pos += step) {
        if constexpr (weak) {
            int main = 0, green = 0, other = 0;
            for (int j = -2; j <= 2; ++j) {
                const auto& p = crop.at<cv::Vec3b>(pos + (side % 2 ? cv::Point(0, j) : cv::Point(j, 0)));
                main += p[channel];
                green += p[1];
                other += p[2 - channel];
            }
            color[i] = main - std::max(green, other);
            light[i] = (2 * main - green - other) * 0.1f;
        } else {
            const auto& p = crop.at<cv::Vec3b>(pos);
            color[i] = p[channel] - std::max(p[1], p[2 - channel]);
            light[i] = p[channel] + 0.65f * p[1] - 0.45f * p[2 - channel];
        }
    }
    for (int i = radius; i <= last; ++i) {
        if (light[i] <= light[i - 1] || light[i] < light[i + 1]) continue;
        if (weak ? color[i] < 5 * 7 : *std::max_element(color + i - 2, color + i + 3) < 16) continue;
        // Use the higher background on either flank to handle asymmetric bloom.
        const float bg = std::max(*std::min_element(light + i - radius, light + i),
                                  *std::min_element(light + i + 1, light + i + radius + 1));
        const float contrast = light[i] - bg;
        if (contrast < (weak ? 6 : 15)) continue;
        const float floor = bg + 0.3f * contrast;
        int l = i, r = i;
        while (l > i - radius && light[l - 1] > floor) --l;
        while (r < i + radius && light[r + 1] > floor) ++r;
        float sum = 0, moment = 0;
        for (int j = l; j <= r; ++j) {
            sum += light[j] - floor;
            moment += (j - pad) * (light[j] - floor);
        }
        // A second, dimmer ridge at the mask boundary is common in video.
        // Favor the bright LED core over its colored halo.
        const float energy = std::min(contrast, 120.f) + 0.8f * light[i];
        peaks.values[peaks.size++] = {moment / sum, energy};
        i = r;
    }
}

struct Line {
    cv::Point2f a, b;
    float offset, slope;
    std::vector<cv::Point2f> samples;
};

// A small slope/intercept accumulator seeds the fit even when several profiles
// contain stronger, inconsistent peaks. Only one observation per profile can
// contribute to the subsequent least-squares fit.
template<bool weak = false>
bool fitLine(const cv::Mat& crop, int channel, int side, Line& line) {
    std::array<Profile, kCount> profiles;
    int available = 0;
    for (int i = 0; i < kCount; ++i) {
        ridges<weak>(crop, channel, side, i + kPad, profiles[i]);
        available += profiles[i].size > 0;
    }
    if (available < kMinInliers) return false;
    float best = 0, slope = 0, offset = 0;
    for (int s = -8; s <= 8; ++s) {
        float bins[3][24]{};
        for (int i = 0; i < kCount; ++i) {
            auto& band = bins[i / 16];
            for (auto peak : profiles[i]) {
                const int bin = cvRound(peak.depth - 0.04f * s * (i - 23.5f)) + 5;
                if (bin > 0 && bin < 23) {
                    const float weight = peak.strength;
                    band[bin - 1] += weight * 0.6f;
                    band[bin] += weight;
                    band[bin + 1] += weight * 0.6f;
                }
            }
        }
        for (int j = 4; j <= 18; ++j) {
            // Reward support near both ends over a bright central stroke.
            const float support = bins[0][j] + bins[1][j] + bins[2][j] +
                                  1.4f * std::min(bins[0][j], bins[2][j]);
            const float score = support / (1 + 0.035f * std::abs(s) +
                0.12f * std::max(0, 7 - j) + 0.20f * std::max(0, j - 13));
            if (score <= best) continue;
            best = score;
            offset = float(j - 5);
            slope = s * 0.04f;
        }
    }
    for (float limit : {2.3f, 1.7f, 1.4f}) {
        float sx = 0, sy = 0, xx = 0, xy = 0;
        int left = 0, right = 0;
        line.samples.clear();
        for (int i = 0; i < kCount; ++i) {
            const float x = i - 23.5f;
            float nearest = limit, y = 0;
            for (auto peak : profiles[i]) {
                const float d = std::abs(peak.depth - slope * x - offset);
                if (d < nearest) { nearest = d; y = peak.depth; }
            }
            if (nearest == limit) continue;
            sx += x; sy += y; xx += x * x; xy += x * y;
            left += i < 16; right += i >= 32;
            line.samples.push_back(local(side, x + 31.5f, y));
        }
        const float n = float(line.samples.size());
        if (n < kMinInliers || left < 5 || right < 5) return false;
        slope = (n * xy - sx * sy) / (n * xx - sx * sx);
        offset = (sy - slope * sx) / n;
    }
    if (std::abs(slope) > 0.33f || offset - 31.5f * std::abs(slope) < -3 ||
        offset + 31.5f * std::abs(slope) > 20) return false;
    if (std::abs(slope) > 0.20f && line.samples.size() < 34) return false;
    if (offset > 9 && line.samples.size() < 34) return false;
    line.offset = offset;
    line.slope = slope;
    line.a = local(side, 0, offset - 31.5f * slope);
    line.b = local(side, 63, offset + 31.5f * slope);
    return true;
}

bool valid(const Corners& pts, cv::Size size) {
    for (int i = 0; i < 4; ++i) {
        auto p = pts[i], u = pts[(i + 1) % 4] - p, v = pts[(i + 2) % 4] - pts[(i + 1) % 4];
        if (!(p.x >= 0 && p.x <= size.width - 1 && p.y >= 0 && p.y <= size.height - 1 &&
              u.dot(u) >= 100 && u.cross(v) > 0.4 * cv::norm(u) * cv::norm(v))) return false;
    }
    return pts[0].x + pts[3].x < pts[1].x + pts[2].x &&
           pts[0].y + pts[1].y < pts[2].y + pts[3].y;
}
}  // namespace

bool fitRimCorners(const cv::Mat& bgr, Plate& plate) {
    plate.points.clear();
    plate.center = plate.center_norm = {};
    plate.fit_rms_px = 0;
    plate.min_inliers = 0;
    if (bgr.empty() || bgr.dims != 2 || bgr.type() != CV_8UC3 ||
        (plate.color != Color::Red && plate.color != Color::Blue))
        throw std::invalid_argument("Expected a BGR frame and a red or blue plate");
    if (!valid(plate.box, bgr.size())) return false;
    const auto inverse = cv::getPerspectiveTransform(patch.data(), plate.box.data());
    cv::Mat crop;
    cv::warpPerspective(bgr, crop, inverse, {80, 80}, cv::INTER_LINEAR | cv::WARP_INVERSE_MAP,
                        cv::BORDER_REPLICATE);
    std::array<Line, 4> lines;
    const int channel = plate.color == Color::Red ? 2 : 0;
    int weak = -1;
    for (int i = 0; i < 4; ++i) {
        if (fitLine(crop, channel, i, lines[i])) continue;
        if (weak >= 0) return false;
        weak = i;
    }
    if (weak >= 0 && !fitLine<true>(crop, channel, weak, lines[weak])) return false;
    // A digit stroke can mimic a missing side, but it sits much farther
    // inside the enclosing rectangle than the opposite LED centerline.
    for (int i = 0; i < 2; ++i) {
        if (std::abs(lines[i].offset - lines[i + 2].offset) > 7.5f) return false;
        // Opposite sides are traversed in reverse with reversed depth, so
        // their slopes agree for a rectangle. Allow moderate perspective.
        if (weak >= 0 && std::abs(lines[i].slope - lines[i + 2].slope) > 0.18f) return false;
    }

    Corners points;
    for (int i = 0; i < 4; ++i) {
        const auto& s = lines[(i + 3) % 4];
        const auto& t = lines[i];
        const auto u = s.b - s.a, v = t.b - t.a;
        points[i] = s.a + u * ((t.a - s.a).cross(v) / u.cross(v));
    }
    cv::perspectiveTransform(points, points, inverse);
    if (!valid(points, bgr.size())) return false;
    double squared = 0;
    int count = 0, weakest = kCount;
    for (int i = 0; i < 4; ++i) {
        auto& samples = lines[i].samples;
        cv::perspectiveTransform(samples, samples, inverse);
        const auto edge = points[(i + 1) % 4] - points[i];
        const double length = cv::norm(edge);
        for (auto p : samples) {
            const double d = edge.cross(p - points[i]) / length;
            squared += d * d;
        }
        weakest = std::min(weakest, int(samples.size()));
        count += int(samples.size());
    }
    plate.points.assign(points.begin(), points.end());
    for (auto p : points) plate.center += p * 0.25f;
    plate.center_norm = {plate.center.x / bgr.cols, plate.center.y / bgr.rows};
    plate.fit_rms_px = float(std::sqrt(squared / count));
    plate.min_inliers = weakest;
    return true;
}
}  // namespace armor27

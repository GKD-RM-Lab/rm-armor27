#include "armor27/detector.hpp"
#include "geometry.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace armor27 {
namespace {
// The padded warp keeps both flanks of the LED peaks even when the detection
// box touches a bright center. All distances below are in this 64-pixel patch.
constexpr int kPad = 8, kCount = 48, kMinInliers = 22, kMinSplit = 6;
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

// For a single dim side, average five and, if necessary, seven profiles
// along the edge and only search close to the rim to avoid interior strokes.
template<int window>
void ridges(const cv::Mat& crop, int channel, int side, int x, Profile& peaks) {
    constexpr bool weak = window > 0;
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
            for (int j = -window; j <= window; ++j) {
                const auto& p = crop.at<cv::Vec3b>(pos + (side % 2 ? cv::Point(0, j) : cv::Point(j, 0)));
                main += p[channel];
                green += p[1];
                other += p[2 - channel];
            }
            color[i] = main - std::max(green, other);
            light[i] = (2 * main - green - other) * (0.5f / (2 * window + 1));
        } else {
            const auto& p = crop.at<cv::Vec3b>(pos);
            color[i] = p[channel] - std::max(p[1], p[2 - channel]);
            light[i] = p[channel] + 0.65f * p[1] - 0.45f * p[2 - channel];
        }
    }
    for (int i = radius; i <= last; ++i) {
        if (light[i] <= light[i - 1] || light[i] < light[i + 1]) continue;
        if (weak ? color[i] < (2 * window + 1) * 7
                 : *std::max_element(color + i - 2, color + i + 3) < 16) continue;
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
    float offset = 0, slope = 0;
    std::vector<cv::Point2f> samples;
};

// Keep the same support and extrapolation limits for all candidate lines.
bool plausible(float slope, float offset, size_t count) {
    const float tilt = std::abs(slope);
    return count >= kMinInliers && tilt <= 0.33f && offset - 31.5f * tilt >= -3 &&
           offset + 31.5f * tilt <= 20 && (count >= 34 || (tilt <= 0.20f && offset <= 9));
}

using Profiles = std::array<Profile, kCount>;
using Observations = std::array<Peak, kCount>;

// A bright reflection can split the LED response into two ridges. Among
// comparable peaks prefer the inner one, away from the outer colored halo.
// A few isolated extra peaks do not warrant changing a normal fit.
bool splitRidges(const Profiles& profiles, Observations& peaks) {
    int split = 0;
    for (int i = 0; i < kCount; ++i) {
        float best = 0;
        for (auto p : profiles[i]) {
            if (p.depth <= 11) best = std::max(best, p.strength);
        }
        if (best <= 0) continue;
        int strong = 0;
        for (auto p : profiles[i]) {
            if (p.depth > 11) continue;  // Interior strokes can be brighter than the rim.
            if (p.strength >= 0.78f * best) peaks[i] = {p.depth, std::min(best, 150.f)};
            if (p.strength >= std::max(0.30f * best, 40.f)) ++strong;
        }
        split += strong >= 2;
    }
    return split >= kMinSplit;
}

// When neither ridge is continuous, measure one chroma centroid per profile.
// Taper both ends of the window to reduce the influence of strokes and glare.
Observations chromaCenters(const cv::Mat& crop, int channel, int side) {
    Observations centers{};
    const auto step = cv::Point(local(side, 0, 1) - local(side, 0, 0));
    for (int i = 0; i < kCount; ++i) {
        float c[20];
        auto p = cv::Point(local(side, float(i + kPad), -5));
        for (int j = 0; j < 20; ++j, p += step) {
            const auto v = crop.at<cv::Vec3b>(p);
            c[j] = v[channel] - 0.5f * (v[1] + v[2 - channel]);
        }
        const float bg = std::max(*std::min_element(c, c + 6), *std::min_element(c + 13, c + 20));
        const float contrast = *std::max_element(c + 4, c + 16) - bg;
        if (contrast < 12) continue;
        const float floor = bg + 0.30f * contrast;
        float sum = 0, moment = 0;
        for (int j = 1; j <= 16; ++j) {
            const float taper = std::min({1.f, (j + 1) * 0.20f, (17 - j) * 0.25f});
            const float w = std::max(0.f, c[j] - floor) * taper;
            sum += w;
            moment += (j - 5) * w;
        }
        if (sum > 0) centers[i] = {moment / sum, std::min(contrast, 80.f)};
    }
    return centers;
}

// Cauchy weights progressively suppress outlying profiles. In the ambiguous
// centroid case, bias the slope toward the measured box edge in patch space.
bool refit(const Observations& data, int side, bool centroid, Line& line) {
    float slope = 0, offset = line.offset;
    for (float scale : {6.f, 2.5f, 1.4f}) {
        float sum = 0, sx = 0, sy = 0, xx = 0, xy = 0;
        for (int i = 0; i < kCount; ++i) {
            const float x = i - 23.5f, y = data[i].depth;
            const float u = (y - slope * x - offset) / scale;
            const float w = data[i].strength / (1 + u * u);
            sum += w;
            sx += w * x; sy += w * y; xx += w * x * x; xy += w * x * y;
        }
        if (sum <= 0 || sum * xx - sx * sx < 1.f) return false;
        if (centroid) xx += 90.f * sum;
        slope = (sum * xy - sx * sy) / (sum * xx - sx * sx);
        offset = (sy - slope * sx) / sum;
    }
    if (std::abs(slope - line.slope) > 0.32f || std::abs(offset - line.offset) > 7.5f) return false;
    int left = 0, right = 0, close = 0;
    std::vector<cv::Point2f> inliers;
    inliers.reserve(kCount);
    for (int i = 0; i < kCount; ++i) {
        if (data[i].strength <= 0) continue;
        const float distance = std::abs(data[i].depth - offset - slope * (i - 23.5f));
        if (distance >= 2.3f) continue;
        close += distance < 1.f;
        left += i < 16; right += i >= 32;
        inliers.push_back(local(side, float(i + kPad), data[i].depth));
    }
    if ((!centroid && close < 40) || left < 5 || right < 5 ||
        !plausible(slope, offset, inliers.size())) return false;
    line.samples.swap(inliers);
    line.slope = slope;
    line.offset = offset;
    return true;
}

// A small slope/intercept accumulator seeds the fit even when several profiles
// contain stronger, inconsistent peaks. Only one observation per profile can
// contribute to the subsequent least-squares fit.
template<int window = 0>
bool fitLine(const cv::Mat& crop, int channel, int side, Line& line) {
    Profiles profiles;
    int available = 0, multiple = 0;
    for (int i = 0; i < kCount; ++i) {
        ridges<window>(crop, channel, side, i + kPad, profiles[i]);
        available += profiles[i].size > 0;
        multiple += profiles[i].size > 1;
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
    if (!plausible(slope, offset, line.samples.size())) return false;
    line.offset = offset;
    line.slope = slope;
    if (window == 0 && multiple >= kMinSplit) {
        Observations peaks{};
        if (splitRidges(profiles, peaks) && !refit(peaks, side, false, line))
            refit(chromaCenters(crop, channel, side), side, true, line);
    }
    line.a = local(side, 0, line.offset - 31.5f * line.slope);
    line.b = local(side, 63, line.offset + 31.5f * line.slope);
    return true;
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
    if (!detail::validRim(plate.box, bgr.size())) return false;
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
    if (weak >= 0 && !fitLine<2>(crop, channel, weak, lines[weak]) &&
        !fitLine<3>(crop, channel, weak, lines[weak])) return false;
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
    if (!detail::validRim(points, bgr.size())) return false;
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

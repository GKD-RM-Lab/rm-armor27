#include "features.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

#include <opencv2/imgproc.hpp>

namespace armor27 {
namespace {

constexpr int kSize = 46;
// The bank is ordered by manual page, independently of enum or robot numbers.
constexpr std::array<Label, 6> labels{Label::One, Label::Three, Label::Four,
                                      Label::Sentry, Label::Base, Label::Outpost};
constexpr int kClasses = labels.size();
constexpr int kTemplates = 2 * kClasses;
constexpr int kPixels = kSize * kSize;
const cv::Rect inner{9, 9, kSize, kSize};
const Corners square{{{0, 0}, {63, 0}, {63, 63}, {0, 63}}};
const Corners rimTarget{{{2, 2}, {61, 2}, {61, 61}, {2, 61}}};

cv::Mat warp(const cv::Mat& src, const Corners& from, const Corners& to) {
    cv::Mat out;
    cv::warpPerspective(src, out, cv::getPerspectiveTransform(from.data(), to.data()), {64, 64});
    return out;
}

// Interpolate adjacent order statistics without fully sorting the patch.
std::pair<float, float> percentiles(const cv::Mat& patch, int low, int high) {
    std::array<float, kPixels> data;
    for (int y = 0; y < kSize; ++y)
        std::copy_n(patch.ptr<float>(y), kSize, data.data() + y * kSize);
    auto first = data.begin();
    auto quantile = [&](int p) {
        const double rank = (p / 100.0) * (kPixels - 1);
        const auto i = static_cast<int>(rank);
        auto pos = data.begin() + i;
        std::nth_element(first, pos, data.end());
        first = pos + 1;
        const float a = *pos, b = *std::min_element(first, data.end());
        return static_cast<float>(a + (b - a) * (rank - i));
    };
    const float a = quantile(low);
    return {a, quantile(high)};
}

// Traverse inward from top, bottom, left and right, ignoring chamfered corners.
cv::Point strip(int side, int along, int depth) {
    const int across = side % 2 ? 63 - depth : depth;
    return side < 2 ? cv::Point(along + 8, across) : cv::Point(across, along + 8);
}

bool hasTeamRim(const cv::Mat& crop, int channel) {
    int sides = 0;
    for (int side = 0; side < 4; ++side) {
        int hits = 0;
        for (int i = 0; i < 48; ++i) {
            for (int d = 0; d < 13; ++d) {
                const auto& p = crop.at<cv::Vec3b>(strip(side, i, d));
                if (p[channel] - std::max(p[1], p[2 - channel]) > 12) {
                    ++hits;
                    break;
                }
            }
        }
        if (hits >= 16) ++sides;
    }
    return sides >= 3;
}

struct Edge {
    float offset = 2, slope = 0;
    bool visible = false, reliable = false;
};

Edge fitEdge(const cv::Mat& light, int side, float low, float span) {
    const float threshold = low + std::max(12.f, 0.30f * span);
    std::array<float, 48> peaks{};
    std::array<bool, 48> keep{};
    int count = 0;
    for (int i = 0; i < 48; ++i) {
        float best = -std::numeric_limits<float>::infinity();
        for (int d = 0; d < 13; ++d) {
            const float v = light.at<float>(strip(side, i, d));
            if (v > threshold) keep[i] = true;
            const float biased = v - 0.017f * span * d;
            if (biased > best) {
                best = biased;
                peaks[i] = static_cast<float>(d);
            }
        }
        count += keep[i];
    }
    if (count < 21) return {};
    Edge edge;
    edge.visible = true;
    // Fit twice, discarding outliers caused by glare or missing LEDs.
    for (int pass = 0; pass < 2; ++pass) {
        float sx = 0, sy = 0;
        for (int i = 0; i < 48; ++i) {
            if (!keep[i]) continue;
            sx += i - 23.5f;
            sy += peaks[i];
        }
        if (count < 16) return edge;
        const float mx = sx / count;
        float xy = 0, xx = 0;
        for (int i = 0; i < 48; ++i) {
            if (!keep[i]) continue;
            const float dx = i - 23.5f - mx;
            xy += dx * peaks[i];
            xx += dx * dx;
        }
        const float slope = std::clamp(xy / std::max(xx, 1.f), -0.18f, 0.18f);
        const float offset = sy / count - slope * mx;
        for (int i = 0; i < 48; ++i) {
            if (keep[i] && std::abs(peaks[i] - (offset + slope * (i - 23.5f))) >= 3.2f) {
                keep[i] = false;
                --count;
            }
        }
        if (pass == 1 && count >= 16) edge = {offset, slope, true, true};
    }
    return edge;
}

struct Rim {
    std::optional<Corners> corners;
    bool strong = false;
};

std::optional<Rim> fitRim(const cv::Mat& light) {
    const auto [low, high] = percentiles(light(inner), 25, 97);
    const float span = high - low;
    if (span < 22) return std::nullopt;
    std::array<Edge, 4> edges;
    int good = 0;
    for (int i = 0; i < 4; ++i) {
        edges[i] = fitEdge(light, i, low, span);
        good += edges[i].reliable;
    }
    if (!(edges[0].visible && edges[1].visible) && !(edges[2].visible && edges[3].visible))
        return std::nullopt;
    if (good < 3) return Rim{};  // Keep the original crop, but require a stronger symbol.

    Corners corners;
    for (int i = 0; i < 4; ++i) {
        const bool right = i == 1 || i == 2, bottom = i >= 2;
        const auto& h = edges[bottom ? 1 : 0];
        const auto& v = edges[right ? 3 : 2];
        const float x0 = right ? 63 - v.offset : v.offset, dx = right ? -v.slope : v.slope;
        const float y0 = bottom ? 63 - h.offset : h.offset, dy = bottom ? -h.slope : h.slope;
        const float x = (x0 + dx * (y0 - 31.5f - 31.5f * dy)) / (1 - dx * dy);
        corners[i] = {x, y0 + dy * (x - 31.5f)};
    }
    return Rim{corners, span >= 0.8f * low};
}

void normalizePatch(cv::Mat& patch, double floor = 1e-6) {
    patch /= std::max(floor, cv::norm(patch));
}

// Removing column means emphasizes short horizontal strokes (e.g. 3 vs 7).
void verticalDetail(const cv::Mat& patch, cv::Mat& detail) {
    cv::Mat mean;
    cv::reduce(patch, mean, 0, cv::REDUCE_AVG, CV_32F);
    cv::repeat(mean, kSize, 1, detail);
    cv::subtract(patch, detail, detail);
    normalizePatch(detail, 0.23);
}

using Scores = std::array<float, kClasses>;

std::pair<cv::Mat, float> makeFeature(const cv::Mat& patch) {
    const auto [low, high] = percentiles(patch(inner), 12, 98);
    cv::Mat feature;
    cv::max(patch(inner), low, feature);
    cv::min(feature, high, feature);
    cv::GaussianBlur(feature, feature, {}, 2.0);
    feature -= cv::mean(feature);
    normalizePatch(feature);
    return {feature, high - low};
}

float matchPatch(const cv::Mat& patch, const cv::Mat& bank, const cv::Mat& details,
                 Scores& scores) {
    const auto [feature, contrast] = makeFeature(patch);
    cv::Mat padded, shifted, detail;
    cv::copyMakeBorder(feature, padded, 0, 0, 4, 4, cv::BORDER_REPLICATE);
    for (int x = 0; x <= 8; x += 2) {
        const auto view = padded.colRange(x, x + kSize);
        cv::subtract(view, cv::mean(view), shifted);
        normalizePatch(shifted);
        verticalDetail(shifted, detail);
        const auto shapeRow = shifted.reshape(1, 1), detailRow = detail.reshape(1, 1);
        for (int i = 0; i < kTemplates; ++i) {
            const float shape = static_cast<float>(shapeRow.dot(bank.row(i)));
            const float strokes = static_cast<float>(detailRow.dot(details.row(i)));
            auto& score = scores[i % kClasses];  // Pool both colors before ranking classes.
            score = std::max(score, 0.58f * shape + 0.42f * strokes);
        }
    }
    return contrast;
}

cv::Mat makeLight(const cv::Mat& crop, int channel) {
    cv::Mat light(64, 64, CV_32F);
    for (int y = 0; y < 64; ++y) {
        const auto* pixels = crop.ptr<cv::Vec3b>(y);
        auto* row = light.ptr<float>(y);
        for (int x = 0; x < 64; ++x) {
            const auto& p = pixels[x];
            row[x] = p[channel] + 0.60f * p[1] - 0.35f * p[2 - channel];
        }
    }
    return light;
}

}  // namespace

cv::Mat detail::referenceFeature(const cv::Mat& bgr, Color team, const Corners& box) {
    const int channel = team == Color::Red ? 2 : 0;
    const auto crop = warp(bgr, box, square);
    if (!hasTeamRim(crop, channel)) throw std::runtime_error("Missing team-colored rim");
    const auto light = makeLight(crop, channel);
    const auto rim = fitRim(light);
    if (!rim || !rim->corners) throw std::runtime_error("Cannot fit template rim");
    const auto [feature, contrast] = makeFeature(warp(light, *rim->corners, rimTarget));
    if (contrast < 25 || !cv::checkRange(feature)) throw std::runtime_error("Invalid glyph");
    return feature;
}

const char* toString(Color color) {
    switch (color) {
        case Color::Red: return "red";
        case Color::Blue: return "blue";
        case Color::Both: return "both";
    }
    throw std::invalid_argument("Invalid armor color");
}

const char* toString(Label label) {
    switch (label) {
        case Label::One: return "one";
        case Label::Three: return "three";
        case Label::Four: return "four";
        case Label::Sentry: return "sentry";
        case Label::Base: return "base";
        case Label::Outpost: return "outpost";
        case Label::Unknown: return "unknown";
    }
    throw std::invalid_argument("Invalid armor label");
}

std::optional<int> Plate::number() const noexcept {
    switch (label) {
        case Label::One: return 1;
        case Label::Three: return 3;
        case Label::Four: return 4;
        case Label::Sentry: return 7;
        default: return std::nullopt;
    }
}

Classifier::Classifier()
    : templates_(kTemplates, kPixels, CV_32F), details_(templates_.size(), CV_32F) {
    static constexpr std::uint32_t words[] = {
#include "templates.inc"
    };
    static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);
    static_assert(sizeof(words) == kTemplates * kPixels * sizeof(float));
    std::memcpy(templates_.data, words, sizeof(words));
    if (!cv::checkRange(templates_)) throw std::runtime_error("Non-finite template bank");
    for (int i = 0; i < kTemplates; ++i) {
        auto detail = details_.row(i).reshape(1, kSize);
        verticalDetail(templates_.row(i).reshape(1, kSize), detail);
    }
}

std::optional<Plate> Classifier::classify(const cv::Mat& crop, Color color) const {
    const float x = static_cast<float>(crop.cols - 1), y = static_cast<float>(crop.rows - 1);
    return classify(crop, Corners{{{0, 0}, {x, 0}, {x, y}, {0, y}}}, color);
}

std::optional<Plate> Classifier::classify(const cv::Mat& bgr, const Corners& box, Color color) const {
    if (bgr.empty() || bgr.dims != 2 || bgr.type() != CV_8UC3)
        throw std::invalid_argument("Expected a nonempty CV_8UC3 BGR image");
    if (color != Color::Both && color != Color::Red && color != Color::Blue)
        throw std::invalid_argument("Invalid armor color");

    // Allow a tilted rim to extend slightly outside the frame. Reject malformed
    // quads before computing the homography, including crossed or reversed edges.
    const double extent = 2.0 * std::max(bgr.cols, bgr.rows);
    for (const auto& p : box) {
        if (!(std::abs(p.x) <= extent && std::abs(p.y) <= extent)) return std::nullopt;
    }
    for (int i = 0; i < 4; ++i) {
        const auto edge = box[(i + 1) % 4] - box[i];
        const auto next = box[(i + 2) % 4] - box[(i + 1) % 4];
        if (edge.dot(edge) < 4 || edge.cross(next) < 1) return std::nullopt;
    }
    if (box[0].x + box[3].x >= box[1].x + box[2].x ||
        box[0].y + box[1].y >= box[2].y + box[3].y) return std::nullopt;
    const float aspect = static_cast<float>(cv::norm(box[1] - box[0]) / cv::norm(box[2] - box[1]));
    const auto crop = box == square && bgr.size() == cv::Size(64, 64) ? bgr : warp(bgr, box, square);
    const bool red = color != Color::Blue && hasTeamRim(crop, 2);
    const bool blue = color != Color::Red && hasTeamRim(crop, 0);
    if (red == blue) return std::nullopt;  // No rim or conflicting team colors.
    const auto team = red ? Color::Red : Color::Blue;
    const int channel = red ? 2 : 0;
    const auto light = makeLight(crop, channel);
    const auto rim = fitRim(light);
    if (!rim) return std::nullopt;
    Scores scores;
    scores.fill(-std::numeric_limits<float>::infinity());
    float contrast = matchPatch(light, templates_, details_, scores);
    if (rim->corners) {
        const auto aligned = warp(light, *rim->corners, rimTarget);
        contrast = std::max(contrast, matchPatch(aligned, templates_, details_, scores));
    }
    if (contrast < 25) return std::nullopt;
    const auto winner = std::max_element(scores.begin(), scores.end());
    const auto label = labels[winner - scores.begin()];
    const float score = *winner;
    *winner = -std::numeric_limits<float>::infinity();
    const float second = *std::max_element(scores.begin(), scores.end());
    const double threshold = 0.72 + (aspect < 0.55f ? 0.04 : 0) + (rim->strong ? 0 : 0.03);
    const bool accepted = score > threshold && score - second > 0.075f;
    if (!rim->strong && !accepted) return std::nullopt;
    return Plate{team, accepted ? label : Label::Unknown, score, box};
}

}  // namespace armor27

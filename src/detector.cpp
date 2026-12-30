#include "armor27/detector.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include <opencv2/imgproc.hpp>

namespace armor27 {
namespace {

using Histogram = std::array<int, 511>;

// One signed R-B histogram serves both teams. Each stripe owns its counters.
Histogram colorHistogram(const cv::Mat& bgr) {
    const int stripes = std::clamp(static_cast<int>(bgr.total() / 32768), 1, 32);
    std::vector<Histogram> partial(stripes);
    cv::parallel_for_(cv::Range(0, stripes), [&](cv::Range range) {
        for (int i = range.start; i < range.end; ++i) {
            auto& counts = partial[i];
            for (int y = i * bgr.rows / stripes; y < (i + 1) * bgr.rows / stripes; ++y) {
                const auto* p = bgr.ptr<cv::Vec3b>(y);
                for (int x = 0; x < bgr.cols; ++x) ++counts[255 + p[x][2] - p[x][0]];
            }
        }
    });
    Histogram hist{};
    for (const auto& part : partial) {
        for (size_t k = 0; k < hist.size(); ++k) hist[k] += part[k];
    }
    return hist;
}

struct Threshold {
    int difference;
    int intensity;
};

std::optional<Threshold> threshold(const Histogram& hist, Color team) {
    const int sign = team == Color::Red ? 1 : -1;
    int peak = 255;
    while (peak >= 18 && !hist[255 + sign * peak]) --peak;
    if (peak < 18) return std::nullopt;
    // Use the 96th brightest pixel to limit the influence of a few hot pixels.
    int tail = peak, count = 0;
    while (tail > 0 && (count += hist[255 + sign * tail]) < 96) --tail;
    const double capped = std::min<double>(peak, std::max(40.0, 1.35 * tail));
    const int cutoff = std::clamp(static_cast<int>(0.21 * capped), 16, 48);
    return Threshold{cutoff, cutoff + std::min(20, static_cast<int>(0.17 * capped))};
}

template<int Channel>
void makeMask(const cv::Mat& bgr, cv::Mat& mask, Threshold t) {
    cv::parallel_for_(cv::Range(0, bgr.rows), [&](cv::Range rows) {
        for (int y = rows.start; y < rows.end; ++y) {
            const auto* p = bgr.ptr<cv::Vec3b>(y);
            auto* dst = mask.ptr<uchar>(y);
            for (int x = 0; x < bgr.cols; ++x) {
                const int main = p[x][Channel], other = p[x][2 - Channel];
                dst[x] = ((main >= t.intensity) & (main - other >= t.difference)) ? 255 : 0;
            }
        }
    }, std::max(1.0, bgr.total() / 32768.0));
}

}  // namespace

std::vector<Plate> Detector::detect(const cv::Mat& bgr, Color color, bool fitCorners) {
    if (bgr.empty() || bgr.dims != 2 || bgr.type() != CV_8UC3)
        throw std::invalid_argument("Expected a nonempty CV_8UC3 BGR image");
    if (color != Color::Both && color != Color::Red && color != Color::Blue)
        throw std::invalid_argument("Invalid armor color");

    const auto hist = colorHistogram(bgr);
    std::vector<Plate> results;
    for (const Color team : {Color::Red, Color::Blue}) {
        if (color != Color::Both && team != color) continue;
        const auto t = threshold(hist, team);
        if (!t) continue;
        mask_.create(bgr.size(), CV_8U);
        const auto apply = team == Color::Red ? makeMask<2> : makeMask<0>;
        apply(bgr, mask_, *t);
        if (cv::countNonZero(mask_) > 0.30 * bgr.total()) apply(bgr, mask_, {62, 81});

        const auto bounds = cv::boundingRect(mask_);
        if (bounds.empty()) continue;
        // Keep a four-pixel halo for the two passes of a 5x5 closing operation.
        const cv::Rect roi = cv::Rect(bounds.x - 4, bounds.y - 4, bounds.width + 8,
                                      bounds.height + 8) & cv::Rect({}, bgr.size());
        closed_.create(bgr.size(), CV_8U);
        cv::Mat closed = closed_(roi);
        static const auto kernel = cv::getStructuringElement(cv::MORPH_RECT, {5, 5});
        cv::morphologyEx(mask_(roi), closed, cv::MORPH_CLOSE, kernel, {-1, -1}, 1,
                         cv::BORDER_CONSTANT | cv::BORDER_ISOLATED);
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(closed, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE, roi.tl());
        std::vector<cv::Point> hull;
        for (const auto& contour : contours) {
            if (contour.size() < 3) continue;
            const auto rect = cv::minAreaRect(contour);
            const auto w = rect.size.width, h = rect.size.height;
            if (std::min(w, h) < 12 || std::max(w, h) < 22) continue;
            cv::convexHull(contour, hull);
            if (cv::contourArea(hull) < 0.64 * w * h) continue;
            Corners box;
            rect.points(box.data());
            const auto start = std::min_element(box.begin(), box.end(), [](auto a, auto b) {
                return a.x + a.y < b.x + b.y;
            });
            std::rotate(box.begin(), start, box.end());
            const float aspect = static_cast<float>(cv::norm(box[1] - box[0]) /
                                                    cv::norm(box[2] - box[1]));
            if (aspect <= 0.28f || aspect >= 1.65f) continue;
            if (auto plate = classifier_.classify(bgr, box, team)) {
                if (fitCorners) fitRimCorners(bgr, *plate);
                results.push_back(std::move(*plate));
            }
        }
    }
    return results;
}

std::list<Armor> Detector::detectArmors(const cv::Mat& bgr, Color color) {
    std::list<Armor> armors;
    for (auto& p : detect(bgr, color)) {
        if (p.points.size() != 4) continue;
        const auto rect = cv::boundingRect(p.box) & cv::Rect({}, bgr.size());
        armors.push_back({p.color, p.label, p.score, rect, std::move(p.points), p.center,
                          p.center_norm, p.fit_rms_px, p.min_inliers});
    }
    return armors;
}

void drawPlates(cv::Mat& bgr, const std::vector<Plate>& plates) {
    for (const auto& plate : plates) {
        const bool red = plate.color == Color::Red;
        auto ink = red ? cv::Scalar(46, 42, 188) : cv::Scalar(188, 92, 24);
        std::string text = plate.number() ? std::to_string(*plate.number()) :
                           plate.label == Label::Base ? "BASE" : "OUTPOST";
        if (plate.label == Label::Unknown) {
            text = "?";
            ink = cv::Scalar(30, 94, 150);
        }
        std::vector<cv::Point> pts(plate.box.begin(), plate.box.end());
        cv::polylines(bgr, pts, true, {243, 248, 250}, 1, cv::LINE_AA);
        if (plate.points.size() == 4) {
            const auto& corners = plate.points;
            for (size_t i = 0; i < corners.size(); ++i) {
                const auto dot = i == 0 ? cv::Scalar(0, 222, 255) : cv::Scalar(246, 230, 55);
                cv::circle(bgr, corners[i], 4, {20, 16, 16}, cv::FILLED, cv::LINE_AA);
                cv::circle(bgr, corners[i], 2, dot, cv::FILLED, cv::LINE_AA);
            }
        }
        const auto font = cv::FONT_HERSHEY_SIMPLEX;
        const double scale = text.size() == 1 ? 0.70 : 0.46;
        const int weight = text.size() == 1 ? 2 : 1;
        const auto size = cv::getTextSize(text, font, scale, weight, nullptr);
        const int width = 46 + size.width;
        const auto r = cv::boundingRect(pts);
        const int x = std::max(0, std::min(r.x + (r.width - width) / 2, bgr.cols - width));
        const int y = r.y >= 32 ? r.y - 32 : std::max(0, std::min(r.br().y + 3, bgr.rows - 28));
        cv::rectangle(bgr, {x, y, width, 28}, ink, cv::FILLED);
        cv::putText(bgr, red ? "RED" : "BLUE", {x + 5, y + 18}, font, 0.40,
                    {255, 255, 255}, 1, cv::LINE_AA);
        cv::putText(bgr, text, {x + 39, y + 14 + size.height / 2}, font, scale,
                    {255, 255, 255}, weight, cv::LINE_AA);
    }
}

}  // namespace armor27

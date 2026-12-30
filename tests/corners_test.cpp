#include "armor27/detector.hpp"
#include "../examples/pnp.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

using namespace armor27;
namespace {
// Synthetic camera and panel. Neither is a measurement of the real hardware.
constexpr double W = 0.100, H = 0.088;
const cv::Matx33d K(470, 0, 127.5, 0, 475, 103.5, 0, 0, 1);
const cv::Mat D = (cv::Mat_<double>(1, 5) << -0.08, 0.03, 0.001, -0.002, 0);
const std::vector<cv::Point3d> model{{0, W/2, H/2}, {0, -W/2, H/2},
                                    {0, -W/2, -H/2}, {0, W/2, -H/2}};

void require(bool good, const char* message) {
    if (!good) throw std::runtime_error(message);
}

// Draw at 4x resolution, accounting for the half-pixel offset of area averaging.
// Shorten the straight sides so the true intersections are never directly lit.
cv::Mat render(const std::vector<cv::Point2d>& truth, Color color, int variant,
               int missing = -1, int dim = -1, int seed = 0) {
    constexpr int scale = 4;
    cv::Mat high(208 * scale, 256 * scale, CV_8UC3, cv::Scalar::all(18));
    const auto led = color == Color::Red ? cv::Scalar(26, 48, 246) : cv::Scalar(246, 48, 26);
    const auto pixel = [=](cv::Point2d p) {
        return cv::Point(p * scale + cv::Point2d(1.5, 1.5));
    };
    const int thickness = std::max(4, cvRound(0.025 * scale * cv::norm(truth[0] - truth[3])));
    for (int i = 0; i < 4; ++i) {
        if (i == missing) continue;
        const auto a = truth[i], b = truth[(i + 1) % 4], c = truth[(i + 2) % 4];
        auto at = [&](double f) { return pixel(a + (b - a) * f); };
        if (variant == 1) {
            for (int k = 2; k <= 24; ++k)
                cv::circle(high, at(k / 26.), thickness / 2, led, cv::FILLED, cv::LINE_AA);
        } else if (variant == 2) {
            cv::line(high, at(0.08), at(0.39), led, thickness, cv::LINE_AA);
            cv::line(high, at(0.53), at(0.92), led, thickness, cv::LINE_AA);
        } else {
            const auto ink = i == dim ? cv::Scalar::all(18) * 0.86 + led * 0.14 : led;
            cv::line(high, at(0.08), at(0.92), ink, thickness, cv::LINE_AA);
        }
        if ((i + 1) % 4 != missing)
            cv::line(high, at(0.92), pixel(b + (c - b) * 0.08), led, thickness, cv::LINE_AA);
    }
    // Interior strokes and local glare compete against the rim.
    auto glyph = [&](double x, double y) {
        return pixel((truth[0] * (1-x) + truth[1] * x) * (1-y) +
                     (truth[3] * (1-x) + truth[2] * x) * y);
    };
    for (double y : {0.185, 0.5, 0.815})
        cv::line(high, glyph(0.27, y), glyph(0.73, y), led, 2 * thickness);
    cv::line(high, glyph(0.73, 0.185), glyph(0.73, 0.815), led, 2 * thickness);
    if (variant == 3) cv::circle(high, glyph(0.68, 0.01), 3 * thickness, {255,255,255}, cv::FILLED);
    cv::Mat frame;
    cv::resize(high, frame, {256, 208}, 0, 0, cv::INTER_AREA);
    cv::GaussianBlur(frame, frame, {7, 7}, variant >= 3 ? 1.25 : 0.65);
    if (variant >= 2) {
        cv::Mat noise(frame.size(), CV_16SC3);
        cv::RNG rng(42 + variant + seed);
        rng.fill(noise, cv::RNG::NORMAL, 0, 4);
        cv::add(frame, noise, frame, cv::noArray(), CV_8UC3);
    }
    return frame;
}

// Derive a coarse box only from observed pixels. Do not pass the projections
// to the fitter. Isolation from glyph acceptance keeps the denominator fixed.
Plate candidate(const cv::Mat& frame, Color color) {
    cv::Mat mask;
    cv::extractChannel(frame, mask, color == Color::Red ? 2 : 0);
    std::vector<cv::Point> lit;
    cv::findNonZero(mask > 55, lit);
    auto r = cv::minAreaRect(lit);
    Corners box;
    r.points(box.data());
    auto start = std::min_element(box.begin(), box.end(), [](auto a, auto b) {
        return a.x + a.y < b.x + b.y;
    });
    std::rotate(box.begin(), start, box.end());
    return Plate{color, Label::Unknown, 0, box};
}

double p95(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values.at(size_t(std::ceil(values.size() * 0.95)) - 1);
}

void checkOrigin(const cv::Matx33d& front) {
    // With an off-axis, tilted plate, translation should describe the rim
    // center in camera coordinates, even if the pixel origin is shifted.
    cv::Matx33d tilt;
    cv::Rodrigues(cv::Vec3d(0.1, 0.7, -0.1), tilt);
    cv::Vec3d rotation;
    cv::Rodrigues(tilt * front, rotation);
    const cv::Vec3d center(0.045, -0.02, 0.50);
    std::vector<cv::Point2d> image;
    cv::projectPoints(model, rotation, center, K, D, image);
    std::vector<cv::Point2f> points(image.begin(), image.end());
    const auto poses = rim_pnp::solve(points, K, D, W, H);
    require(!poses.empty() && cv::norm(poses.front().tvec_m - center) < 1e-5, "Wrong model origin");
    const cv::Point2f shift = std::accumulate(points.begin(), points.end(), cv::Point2f{}) * 0.25f;
    for (auto& p : points) p -= shift;
    auto shifted = K;
    shifted(0, 2) -= shift.x;
    shifted(1, 2) -= shift.y;
    const auto relative = rim_pnp::solve(points, shifted, D, W, H);
    require(!relative.empty() && cv::norm(relative.front().tvec_m - center) < 1e-5,
            "Pixel origin changed the recovered pose");
}

enum class Reflection { None, Parallel, Crossing, Partial };

// Render another streak of the same team color near the two horizontal LEDs.
// The reflection moves independently of the projected corners.
void addReflection(cv::Mat& image, const std::vector<cv::Point2d>& truth, Color color,
                   Reflection mode, int height, int frame) {
    cv::Mat ghost = cv::Mat::zeros(image.size(), CV_8UC3);
    const auto led = color == Color::Red ? cv::Scalar(10, 32, 220) : cv::Scalar(220, 32, 10);
    for (int side : {0, 2}) {
        const auto a = truth[side], b = truth[side + 1];
        const auto outward = cv::Point2d(b.y - a.y, a.x - b.x) / cv::norm(b - a);
        auto pt = [&](double f, double distance) {
            return cv::Point((a + (b - a) * f + outward * (distance * height)) * 16);
        };
        const int width = std::max(1, cvRound(height * 0.022));
        if (mode == Reflection::Parallel && frame % 3 != 0) {
            const double gain = (frame + side) % 3 == 1 ? 0.86 : 0.48;
            cv::line(ghost, pt(0.11, 0.075), pt(0.89, 0.075), led * gain, width, cv::LINE_AA, 4);
        } else if (mode == Reflection::Crossing) {
            const bool reverse = (frame + side / 2) % 2 != 0;
            cv::line(ghost, pt(0.10, reverse ? 0.085 : -0.02), pt(0.90, reverse ? -0.02 : 0.085),
                     led * 0.88, width, cv::LINE_AA, 4);
        } else if (mode == Reflection::Partial) {
            const double f = frame % 2 == 0 ? 0.09 : 0.49;
            cv::line(ghost, pt(f, 0.078), pt(f + 0.42, 0.078), led * 0.95, width, cv::LINE_AA, 4);
        }
    }
    cv::GaussianBlur(ghost, ghost, {5, 5}, 0.6);
    cv::add(image, ghost, image);
}

// Compare the measured frame-to-frame displacement to the true displacement.
// Never compare different panels or span a failed fit.
void checkMotion(Reflection mode, const char* name, const cv::Matx33d& front, bool stationary = false) {
    std::vector<double> errors, changes, depths;
    int total = 0;
    for (auto color : {Color::Red, Color::Blue})
    for (int height : {44, 64, 88}) {
        std::array<cv::Point2d, 4> previous{};
        CornerStabilizer stabilizer;
        bool consecutive = false;
        for (int frame = 0; frame < 36; ++frame) {
            ++total;
            const double u = stationary ? 0.9 : frame * (2 * CV_PI / 36);
            cv::Matx33d rotation;
            cv::Rodrigues(cv::Vec3d(0.10 * std::cos(u), 0.78 * std::sin(u), 0.18 * std::cos(2*u)), rotation);
            cv::Vec3d r;
            cv::Rodrigues(rotation * front, r);
            const cv::Vec3d t(0.032 * std::sin(2*u), -0.008 * std::cos(3*u), K(1, 1) * H / height);
            std::vector<cv::Point2d> truth;
            cv::projectPoints(model, r, t, K, D, truth);
            auto image = render(truth, color, 0);
            if (mode != Reflection::None) addReflection(image, truth, color, mode, height, frame);
            cv::Mat noise(image.size(), CV_16SC3);
            cv::RNG(1011 + total).fill(noise, cv::RNG::NORMAL, 0, 4);
            cv::add(image, noise, image, cv::noArray(), CV_8UC3);
            std::vector<Plate> plates{candidate(image, color)};
            auto& plate = plates.front();
            fitRimCorners(image, plate);
            stabilizer.update(plates, image.size());
            if (plate.points.empty()) {
                consecutive = false;
                continue;
            }
            for (int i = 0; i < 4; ++i) {
                const auto error = cv::Point2d(plate.points[i]) - truth[i];
                errors.push_back(cv::norm(error));
                if (consecutive) changes.push_back(cv::norm(error - previous[i]));
                previous[i] = error;
            }
            consecutive = true;
            const auto poses = rim_pnp::solve(plate.points, K, D, W, H);
            require(!poses.empty(), "Missing moving panel pose");
            depths.push_back(std::abs(poses.front().tvec_m[2] / t[2] - 1));
        }
    }
    require(depths.size() >= 0.98 * total && !changes.empty(), "Poor moving rim coverage");
    const double worst = *std::max_element(errors.begin(), errors.end());
    std::cout << ",\n  \"" << name << "\": {\"cases\": " << total << ", \"fitted\": " << depths.size()
              << ", \"p95_px\": " << p95(errors) << ", \"max_px\": " << worst
              << ", \"p95_displacement_error_px\": " << p95(changes)
              << ", \"p95_relative_depth_error\": " << p95(depths) << '}';
    const bool crossing = mode == Reflection::Crossing;
    require(p95(errors) < (crossing ? 1.8 : 0.6) && worst < 3 &&
            p95(changes) < (stationary ? 0.15 : 0.9) && p95(depths) < 0.03,
            "Unstable moving corners or pose under reflections");
}

void test() {
    cv::setNumThreads(1);
    const cv::Matx33d front(0, -1, 0, 0, 0, -1, 1, 0, 0);
    checkOrigin(front);
    int n = 0, accepted = 0, missing = 0, falseFits = 0;
    std::vector<double> errors, depths, reprojections, dimErrors, dimDepths;
    int dimCases = 0, noisyFalseFits = 0, glareFalseFits = 0;
    for (const auto color : {Color::Red, Color::Blue})
    for (int height : {32, 56, 96, 136})
    for (double yaw : {-55., -30., -10., 0., 22., 48.})
    for (double roll : {-14., 0., 12.}) {
        cv::Matx33d rotation;
        cv::Rodrigues(cv::Vec3d(roll * 0.65, yaw, roll) * (CV_PI / 180), rotation);
        cv::Vec3d r;
        cv::Rodrigues(rotation * front, r);
        const cv::Vec3d t(0.004, -0.002, K(1, 1) * H / height);
        std::vector<cv::Point2d> truth;
        cv::projectPoints(model, r, t, K, D, truth);
        // Use identical blur and sensor noise for each dim/absent edge pair.
        // Keep the candidate fixed so a shift in contour bounds cannot hide a false fit.
        for (int side = 0; side < 4; ++side) {
            ++dimCases;
            const auto frame = render(truth, color, 4, -1, side, dimCases);
            auto plate = candidate(frame, color);
            if (fitRimCorners(frame, plate)) {
                require(plate.points.size() == 4 && plate.min_inliers >= 22, "Weak rim support");
                for (int j = 0; j < 4; ++j)
                    dimErrors.push_back(cv::norm(cv::Point2d(plate.points[j]) - truth[j]));
                const auto poses = rim_pnp::solve(plate.points, K, D, W, H);
                require(!poses.empty(), "Missing dim-edge pose");
                dimDepths.push_back(std::abs(poses.front().tvec_m[2] / t[2] - 1));
            }
            auto broken = render(truth, color, 4, side, -1, dimCases);
            if (fitRimCorners(broken, plate)) ++noisyFalseFits;
            // A yellow or cyan reflection has high R-B or B-R but no team dominance.
            const auto glare = color == Color::Red ? cv::Scalar(25, 180, 180) : cv::Scalar(180, 180, 25);
            const auto a = truth[side], b = truth[(side + 1) % 4];
            cv::line(broken, a * 0.9 + b * 0.1, b * 0.9 + a * 0.1,
                     glare, std::max(1, height / 32), cv::LINE_AA);
            if (fitRimCorners(broken, plate)) ++glareFalseFits;
        }
        for (int variant = 0; variant < 4; ++variant) {
            ++n;
            const auto frame = render(truth, color, variant);
            auto plate = candidate(frame, color);
            if (variant == 0) {
                for (int side = 0; side < 4; ++side) {
                    ++missing;
                    const auto broken = render(truth, color, 0, side);
                    auto stale = plate;
                    stale.points.assign(4, {1, 2});
                    if (fitRimCorners(broken, stale)) ++falseFits;
                    else require(stale.points.empty() && stale.min_inliers == 0,
                                 "Stale points after a failed fit");
                }
            }
            if (!fitRimCorners(frame, plate)) continue;
            ++accepted;
            require(plate.points.size() == 4 && plate.min_inliers >= 22 &&
                    std::isfinite(plate.fit_rms_px), "Incomplete fit");
            for (int j = 0; j < 4; ++j)
                errors.push_back(cv::norm(cv::Point2d(plate.points[j]) - truth[j]));
            const auto poses = rim_pnp::solve(plate.points, K, D, W, H);
            require(!poses.empty(), "Missing pose");
            reprojections.push_back(poses.front().reprojection_rms_px);
            depths.push_back(std::abs(poses.front().tvec_m[2] / t[2] - 1));
        }
    }
    require(accepted > 0 && !dimErrors.empty(), "No corner fits");
    const auto mean = std::accumulate(errors.begin(), errors.end(), 0.) / errors.size();
    std::cout << "{\n  \"cases\": " << n << ", \"fitted\": " << accepted
              << ", \"corners\": " << errors.size() << ",\n  \"mean_px\": " << mean
              << ", \"p95_px\": " << p95(errors) << ", \"max_px\": " << *std::max_element(errors.begin(), errors.end())
              << ",\n  \"p95_reprojection_rms_px\": " << p95(reprojections)
              << ", \"p95_relative_depth_error\": " << p95(depths)
              << ",\n  \"missing_edge_cases\": " << missing << ", \"false_fits\": " << falseFits
              << ",\n  \"dim_edge_cases\": " << dimCases << ", \"dim_edge_fitted\": " << dimDepths.size()
              << ",\n  \"dim_edge_p95_px\": " << p95(dimErrors)
              << ", \"dim_edge_max_px\": " << *std::max_element(dimErrors.begin(), dimErrors.end())
              << ", \"dim_edge_p95_relative_depth_error\": " << p95(dimDepths)
              << ",\n  \"noisy_missing_edge_cases\": " << dimCases << ", \"noisy_false_fits\": " << noisyFalseFits
              << ",\n  \"wrong_color_edge_cases\": " << dimCases << ", \"wrong_color_false_fits\": " << glareFalseFits;
    checkMotion(Reflection::None, "motion", front);
    checkMotion(Reflection::Parallel, "parallel_reflection", front);
    checkMotion(Reflection::Crossing, "crossing_reflection", front);
    checkMotion(Reflection::Partial, "partial_reflection", front);
    checkMotion(Reflection::Crossing, "stationary_reflection", front, true);
    std::cout << "\n}\n";
    require(accepted >= 0.93 * n && p95(errors) < 1 && *std::max_element(errors.begin(), errors.end()) < 3,
            "Poor corner accuracy or coverage");
    require(p95(depths) < 0.03 && p95(reprojections) < 1, "Poor synthetic pose");
    require(missing > 0 && !falseFits, "Inferred a missing edge");
    require(!noisyFalseFits, "Inferred a missing edge in noise");
    require(!glareFalseFits, "Mistook a yellow or cyan stripe for a team LED");
    require(dimDepths.size() >= 0.90 * dimCases && p95(dimErrors) < 1 && p95(dimDepths) < 0.03 &&
            *std::max_element(dimErrors.begin(), dimErrors.end()) < 3,
            "Poor dim-edge coverage or pose");
    require(rim_pnp::solve({}, K, D, W, H).empty(), "Invalid quad yielded a pose");
}
}  // namespace

int main() {
    try { test(); }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}

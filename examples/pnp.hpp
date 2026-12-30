#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include <opencv2/calib3d.hpp>

namespace rim_pnp {
struct Pose {
    cv::Vec3d rvec, tvec_m;
    double reprojection_rms_px;
};

// width_m and height_m are the measured distances between opposite LED
// centerlines. Frame origin at the rim center, +Y left, +Z up on the plate.
inline std::vector<Pose> solve(const std::vector<cv::Point2f>& points,
                               const cv::Matx33d& camera_matrix, const cv::Mat& distort_coeffs,
                               double width_m, double height_m) {
    if (points.size() != 4) return {};
    if (!(std::isfinite(width_m) && width_m > 0 && std::isfinite(height_m) && height_m > 0 &&
          cv::checkRange(camera_matrix) && camera_matrix(0, 0) > 0 && camera_matrix(1, 1) > 0 &&
          camera_matrix(2, 2) == 1 && (distort_coeffs.empty() || cv::checkRange(distort_coeffs))))
        throw std::invalid_argument("Invalid calibration or LED rim dimensions");
    for (int i = 0; i < 4; ++i) {
        const auto u = points[(i + 1) % 4] - points[i];
        const auto v = points[(i + 2) % 4] - points[(i + 1) % 4];
        if (!(u.cross(v) > 0) || !std::isfinite(u.cross(v))) return {};
    }
    const double w = width_m / 2, h = height_m / 2;
    const std::vector<cv::Point3d> model{{0, w, h}, {0, -w, h}, {0, -w, -h}, {0, w, -h}};
    std::vector<cv::Vec3d> rotations, translations;
    cv::solvePnPGeneric(model, points, camera_matrix, distort_coeffs, rotations, translations,
                        false, cv::SOLVEPNP_IPPE);
    std::vector<Pose> poses;
    for (size_t i = 0; i < rotations.size(); ++i) {
        const auto& r = rotations[i];
        const auto& t = translations[i];
        if (!cv::checkRange(r) || !cv::checkRange(t)) continue;
        cv::Matx33d R;
        cv::Rodrigues(r, R);
        if (t[2] <= w * std::abs(R(2, 1)) + h * std::abs(R(2, 2))) continue;
        std::vector<cv::Point2d> image;
        cv::projectPoints(model, r, t, camera_matrix, distort_coeffs, image);
        double squared = 0;
        for (int j = 0; j < 4; ++j) {
            const auto delta = image[j] - cv::Point2d(points[j]);
            squared += delta.dot(delta);
        }
        if (std::isfinite(squared)) poses.push_back({r, t, std::sqrt(squared / 4)});
    }
    // A small residual gap between the two solutions can leave tilt ambiguous.
    std::sort(poses.begin(), poses.end(), [](const Pose& a, const Pose& b) {
        return a.reprojection_rms_px < b.reprojection_rms_px;
    });
    return poses;
}
}  // namespace rim_pnp

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

namespace {
cv::FileStorage parse(std::string line) {
    // Some OpenCV JSON readers do not support null. Map absent IDs to a sentinel
    // before parsing, independently of the class name being checked.
    for (auto pos = line.find("null"); pos != std::string::npos; pos = line.find("null", pos + 2))
        line.replace(pos, 4, "-1");
    return cv::FileStorage(line, cv::FileStorage::READ | cv::FileStorage::MEMORY |
                                    cv::FileStorage::FORMAT_JSON);
}

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

// Offline diagnostic only. Use the box for association even when a rim fit
// fails, so an isolated missing fit does not silently disappear from the count.
struct Observation {
    std::string color;
    cv::Point2d center{}, mean{};
    double height;
    bool fitted;
    std::array<cv::Point2d, 4> relative{};

    explicit Observation(const cv::FileNode& plate) : color(plate["color"].string()) {
        const auto box = plate["box"], points = plate["points"];
        const auto pixel = [](const cv::FileNode& p) { return cv::Point2d(double(p[0]), double(p[1])); };
        for (int i = 0; i < 4; ++i) center += pixel(box[i]) * 0.25;
        height = cv::norm(pixel(box[1]) - pixel(box[2]));
        fitted = points.size() == 4;
        if (fitted) {
            for (int i = 0; i < 4; ++i) {
                relative[i] = pixel(points[i]);
                mean += relative[i] * 0.25;
            }
            for (auto& p : relative) p -= mean;
        }
    }
};

using Frame = std::vector<Observation>;

const Observation* uniqueNeighbor(const Observation& p, const Frame& frame) {
    const Observation* found = nullptr;
    for (const auto& q : frame) {
        if (p.color != q.color || cv::norm(p.center - q.center) >= 0.75 * std::max(p.height, q.height))
            continue;
        if (found) return nullptr;
        found = &q;
    }
    return found;
}

struct Stability {
    Frame previous, middle;
    std::vector<double> errors, slowErrors;
    size_t jumps = 0, gaps = 0;

    void add(Frame next) {
        for (const auto& p : middle) {
            const auto* a = uniqueNeighbor(p, previous);
            const auto* b = uniqueNeighbor(p, next);
            if (!a || !b || !a->fitted || !b->fitted) continue;
            if (!p.fitted) {
                ++gaps;
                continue;
            }
            // Remove translation and constant-rate shape changes. Real angular
            // acceleration can still contribute to this residual.
            const bool slow = cv::norm(p.center - a->center) < 2 && cv::norm(p.center - b->center) < 2;
            double worst = 0;
            for (int i = 0; i < 4; ++i) {
                const auto predicted = (a->relative[i] + b->relative[i]) * 0.5;
                errors.push_back(cv::norm(p.relative[i] - predicted));
                // For nearly stationary boxes also check the absolute pixel
                // coordinates, so shaking the whole rim cannot be hidden.
                if (slow) {
                    const auto center = (a->mean + b->mean) * .5;
                    slowErrors.push_back(cv::norm(p.relative[i] + p.mean - predicted - center));
                }
                worst = std::max(worst, errors.back());
            }
            jumps += worst > 2.0;
        }
        previous = std::move(middle);
        middle = std::move(next);
    }

    void report(bool checkSample) {
        if (checkSample) require(errors.size() >= 4 * 900, "Too few matched triplets in red-3");
        if (errors.empty()) return;
        const auto percentile95 = [](std::vector<double>& values) {
            std::sort(values.begin(), values.end());
            return values[size_t(std::ceil(0.95 * values.size())) - 1];
        };
        const double p95 = percentile95(errors);
        if (checkSample) {
            require(p95 < 0.95 && jumps <= 8 && gaps <= 10, "Unstable corners in red-3");
            require(slowErrors.size() >= 4 * 80 && percentile95(slowErrors) < .4,
                    "Unstable low-speed corners in red-3");
        }
        std::cout << ",\n  \"shape_triplets\": " << errors.size() / 4
                  << ",\n  \"shape_p95_px\": " << p95
                  << ",\n  \"shape_triplets_over_2px\": " << jumps
                  << ",\n  \"isolated_fit_gaps\": " << gaps;
        if (!slowErrors.empty()) {
            std::cout << ",\n  \"slow_triplets\": " << slowErrors.size() / 4
                      << ",\n  \"slow_corner_p95_px\": " << percentile95(slowErrors);
        }
    }
};

void compare(const cv::FileNode& p, const cv::FileNode& q) {
    for (const auto key : {"color", "name"})
        require(q[key].isString() && p[key].string() == q[key].string(), "Different color or class");
    require(q["number"].isInt() && int(p["number"]) == int(q["number"]), "Different number");
    require(!q["score"].empty() && std::abs(double(p["score"]) - double(q["score"])) <= 0.0010001,
            "Similarity changed by more than 0.001");
    const auto a = p["box"], b = q["box"];
    require(b.isSeq() && b.size() == 4, "Expected four box vertices");
    for (int i = 0; i < 4; ++i) {
        require(b[i].isSeq() && b[i].size() == 2, "Invalid point");
        for (int j = 0; j < 2; ++j)
            require(b[i][j].isInt() && std::abs(double(a[i][j]) - double(b[i][j])) <= 1,
                    "Vertex moved by more than a pixel");
    }
    const auto expected = p["points"], points = q["points"];
    require(expected.isSeq() && points.isSeq() && expected.size() == points.size() &&
            (points.size() == 0 || points.size() == 4), "Expected zero or four fitted points");
    if (!points.size()) {
        require(q["center"].empty() && q["center_norm"].empty() && q["fit_rms_px"].empty() &&
                q["min_inliers"].empty(), "Stale fit diagnostics");
        return;
    }
    cv::Point2d corners[4], center{};
    for (int i = 0; i < 4; ++i) {
        require(points[i].isSeq() && points[i].size() == 2, "Invalid fitted point");
        for (int j = 0; j < 2; ++j) {
            require(points[i][j].isReal() &&
                    std::abs(double(expected[i][j]) - double(points[i][j])) < 0.2,
                    "Fitted point changed or lost precision");
        }
        corners[i] = {double(points[i][0]), double(points[i][1])};
        center += corners[i] * 0.25;
    }
    for (int i = 0; i < 4; ++i) {
        const auto a = corners[i], b = corners[(i + 1) % 4], c = corners[(i + 2) % 4];
        require((b - a).cross(c - b) > 0, "Mirrored or nonconvex rim");
    }
    for (const auto key : {"center", "center_norm"}) {
        require(q[key].isSeq() && q[key].size() == 2, "Missing center");
        for (int j = 0; j < 2; ++j)
            require(std::abs(double(q[key][j]) - double(p[key][j])) <
                    (std::string(key) == "center" ? 0.2 : 0.0005), "Center changed");
    }
    require(std::abs(double(q["center"][0]) - center.x) < 0.0011 &&
            std::abs(double(q["center"][1]) - center.y) < 0.0011, "Center does not match points");
    require(q["fit_rms_px"].isReal() && double(q["fit_rms_px"]) >= 0 &&
            std::abs(double(q["fit_rms_px"]) - double(p["fit_rms_px"])) < 0.15 &&
            int(q["min_inliers"]) >= 22 && int(q["min_inliers"]) <= 48, "Invalid fit quality");
}
}  // namespace

int main(int argc, char** argv) {
    int frame = 0;
    size_t boxes = 0, threes = 0, unknown = 0, withThree = 0, withTwo = 0;
    size_t fitted = 0, framesWithFit = 0, framesWithTwoFits = 0;
    try {
        require(argc == 3 || argc == 4,
                "Usage: armor27_check reference.jsonl actual.jsonl [annotated-red-3.mp4]");
        std::ifstream reference(argv[1]), actual(argv[2]);
        require(reference && actual, "Unable to open JSONL input");
        std::string a, b;
        Stability stability;
        for (; std::getline(reference, a); ++frame) {
            require(bool(std::getline(actual, b)), "Missing frame");
            const auto ref = parse(a), row = parse(b);
            require(row["frame"].isInt() && int(ref["frame"]) == frame && int(row["frame"]) == frame,
                    "Invalid frame index");
            const auto expected = ref["plates"], plates = row["plates"];
            require(plates.isSeq() && expected.size() == plates.size(), "Candidate count changed");
            int count = 0, fits = 0;
            Frame current;
            for (int j = 0; j < int(plates.size()); ++j) {
                compare(expected[j], plates[j]);
                current.emplace_back(plates[j]);
                fits += current.back().fitted;
                count += plates[j]["name"].string() == "three" && plates[j]["color"].string() == "red";
                unknown += plates[j]["name"].string() == "unknown";
            }
            stability.add(std::move(current));
            fitted += fits;
            framesWithFit += fits > 0;
            framesWithTwoFits += fits == 2;
            boxes += plates.size();
            threes += count;
            withThree += count > 0;
            withTwo += count == 2;
        }
        require(frame && reference.eof() && !std::getline(actual, b) && actual.eof(),
                "Empty input, extra frame or read error");
        if (argc == 4) {
            cv::VideoCapture video(argv[3]);
            require(video.isOpened() && std::abs(video.get(cv::CAP_PROP_FPS) - 30) < 0.01,
                    "Cannot open annotated sample at 30 FPS");
            cv::Mat image;
            int decoded = 0;
            while (video.read(image)) {
                require(image.size() == cv::Size(1280, 720), "Unexpected video resolution");
                if (!decoded) {
                    // The first red ID label is directly above the annotated box.
                    const auto ink = cv::mean(image(cv::Rect(559, 435, 60, 22)));
                    require(ink[2] - ink[0] > 60, "Missing red label overlay on the first frame");
                }
                ++decoded;
            }
            require(decoded == frame, "Annotated video and JSONL have different lengths");
        }
        std::cout << "{\n  \"frames\": " << frame << ",\n  \"with_red_3\": " << withThree
                  << ",\n  \"with_two_red_3s\": " << withTwo << ",\n  \"red_3_boxes\": " << threes
                  << ",\n  \"unclassified_boxes\": " << unknown
                  << ",\n  \"other_typed_boxes\": " << boxes - threes - unknown
                  << ",\n  \"four_point_fits\": " << fitted << ",\n  \"frames_with_fit\": " << framesWithFit
                  << ",\n  \"frames_with_two_fits\": " << framesWithTwoFits;
        stability.report(argc == 4);
        std::cout << "\n}\n";
    } catch (const std::exception& e) {
        std::cerr << "Frame " << frame << ": " << e.what() << '\n';
        return 1;
    }
}

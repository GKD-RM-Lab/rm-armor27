#include "armor27/detector.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace {
using namespace armor27;
using Quad = std::array<cv::Point2f, 4>;

// Hand-measured panel bounds on manual pages 95-100, 72 dpi. These are not
// detector outputs: missing detections must still count against recall.
const std::array<cv::Rect, 12> bounds{{
    {170, 163, 254, 223}, {168, 487, 257, 226}, {165, 114, 264, 232}, {162, 448, 269, 237},
    {163, 114, 268, 236}, {163, 453, 267, 234}, {170, 117, 254, 225}, {165, 461, 263, 233},
    {167, 118, 259, 227}, {166, 465, 261, 230}, {168, 118, 256, 226}, {173, 462, 249, 220}
}};
constexpr std::array<Label, 6> labels{Label::One, Label::Three, Label::Four,
                                      Label::Sentry, Label::Base, Label::Outpost};
constexpr std::array<const char*, 7> conditions{"dim", "glare", "oblique", "motion",
                                                "small", "broken_rim", "mixed"};

cv::Mat distractor(const cv::Mat& panel, Color color, int kind) {
    cv::Mat out = panel.clone();
    const int w = panel.cols, h = panel.rows;
    out(cv::Rect(34, 34, w - 68, h - 68)).setTo(cv::Scalar(20, 17, 21));
    const auto ink = color == Color::Red ? cv::Scalar(22, 38, 250) : cv::Scalar(250, 96, 27);
    const cv::Point center(w / 2, h / 2);
    if (kind == 1) {
        cv::line(out, {w / 2, 41}, {w / 2, h - 41}, ink, 33, cv::LINE_AA);
    } else if (kind == 2) {
        cv::circle(out, center, 68, ink, 17, cv::LINE_AA);
    } else if (kind == 3) {
        for (const auto d : {cv::Point(68, 0), cv::Point(0, 72)})
            cv::line(out, center - d, center + d, ink, 19, cv::LINE_AA);
    } else if (kind >= 4) {
        const auto text = std::string("2589").substr(kind - 4, 1);
        const auto size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 6.6, 17, nullptr);
        cv::putText(out, text, {(w - size.width) / 2, (h + size.height) / 2},
                    cv::FONT_HERSHEY_SIMPLEX, 6.6, ink, 17, cv::LINE_AA);
    }
    return out;
}

struct Sample {
    cv::Mat bgr;
    Quad target;
};

Sample distort(const cv::Mat& panel, const std::string& mode, cv::RNG& rng) {
    const bool small = mode == "small", oblique = mode == "oblique" || mode == "mixed";
    const float height = small ? rng.uniform(24.f, 38.f) : rng.uniform(46.f, 83.f);
    const float width = height * (oblique ? rng.uniform(0.43f, 0.78f) : rng.uniform(0.86f, 1.15f));
    const float angle = rng.uniform(-22.f, 22.f) * float(CV_PI / 180);
    const float shear = oblique ? rng.uniform(-0.17f, 0.17f) : rng.uniform(-0.04f, 0.04f);
    const float taper = oblique ? rng.uniform(-0.15f, 0.15f) : rng.uniform(-0.04f, 0.04f);
    const float cx = rng.uniform(68.f, 76.f), cy = rng.uniform(68.f, 76.f);
    Quad quad{{{-1, -1}, {1, -1}, {1, 1}, {-1, 1}}}, doubled;
    for (int i = 0; i < 4; ++i) {
        auto& p = quad[i];
        const float v = p.y * (1 + p.x * taper);
        const float x = (p.x + shear * v) * width / 2, y = v * height / 2;
        p = {cx + std::cos(angle) * x + std::sin(angle) * y,
             cy - std::sin(angle) * x + std::cos(angle) * y};
        doubled[i] = p * 2.f;
    }
    cv::Mat src = panel.clone();
    if (mode == "broken_rim") {
        const int side = rng.uniform(0, 4);
        const int span = side < 2 ? src.cols : src.rows;
        const int offset = int(span * rng.uniform(0.22f, 0.56f)), length = int(span * 0.23f);
        const cv::Rect gap = side < 2 ? cv::Rect(offset, side ? src.rows - 34 : 0, length, 34)
                                     : cv::Rect(side == 2 ? 0 : src.cols - 34, offset, 34, length);
        src(gap).setTo(cv::Scalar::all(20));
    }
    const float w = float(src.cols - 12), h = float(src.rows - 12);
    const Quad from{{{12, 12}, {w, 12}, {w, h}, {12, h}}};
    cv::Mat image;
    cv::Scalar bg;
    for (int k = 0; k < 3; ++k) bg[k] = rng.uniform(13., 40.);
    cv::warpPerspective(src, image, cv::getPerspectiveTransform(from.data(), doubled.data()),
                        {288, 288}, cv::INTER_LINEAR, cv::BORDER_CONSTANT, bg);
    cv::resize(image, image, {144, 144}, 0, 0, cv::INTER_AREA);
    image.convertTo(image, CV_32F);
    if (mode == "motion" || mode == "mixed") {
        const int n = 2 * rng.uniform(1, 4) + 1, slope = rng.uniform(-1, 2);
        cv::Mat kernel = cv::Mat::zeros(n, n, CV_32F);
        cv::line(kernel, {0, n / 2 - slope}, {n - 1, n / 2 + slope}, 1);
        cv::filter2D(image, image, -1, kernel / cv::sum(kernel)[0]);
    }
    if (mode == "glare") {
        const float gx = rng.uniform(46.f, 98.f), gy = rng.uniform(46.f, 98.f);
        image *= rng.uniform(1.3, 1.9);
        const float intensity = rng.uniform(90.f, 160.f);
        for (int y = 0; y < image.rows; ++y) {
            auto* p = image.ptr<cv::Vec3f>(y);
            for (int x = 0; x < image.cols; ++x) {
                const float d2 = (x - gx) * (x - gx) + (y - gy) * (y - gy);
                p[x] += cv::Vec3f::all(intensity * std::exp(-d2 / 250));
            }
        }
    } else if (mode == "dim" || mode == "mixed") {
        image *= mode == "dim" ? rng.uniform(0.28, 0.62) : rng.uniform(0.65, 1.18);
    }
    cv::Mat noise(image.size(), image.type());
    rng.fill(noise, cv::RNG::NORMAL, cv::Scalar::all(0), cv::Scalar::all(3));
    image += noise;
    image.convertTo(image, CV_8U);
    // Reserve one random draw so subsequent samples retain their seeded poses and noise.
    if (small || mode == "mixed") rng.next();
    return {image, quad};
}

enum Outcome { Correct, Unknown, Miss, Wrong };
using Counts = std::array<int, 4>;

Outcome evaluate(const std::vector<Plate>& plates, const Quad& target, Color color, Label label) {
    const Plate* typed = nullptr;
    for (const auto& plate : plates) {
        if (plate.label == Label::Unknown) continue;
        if (typed || plate.label != label || plate.color != color) return Wrong;
        typed = &plate;
    }
    if (!typed) return plates.empty() ? Miss : Unknown;
    std::vector<cv::Point2f> box, truth(target.begin(), target.end()), intersection;
    for (const auto& p : typed->box) box.emplace_back(cvRound(p.x), cvRound(p.y));
    const double area = cv::intersectConvexConvex(box, truth, intersection);
    const double iou = area / (cv::contourArea(box) + cv::contourArea(truth) - area);
    return iou >= 0.5 ? Correct : Wrong;
}

// Keep the plate at its original pixel size. Translate the ground truth with it.
void centerOnFrame(Sample& sample, cv::Mat& frame) {
    const cv::Point offset((frame.cols - sample.bgr.cols) / 2, (frame.rows - sample.bgr.rows) / 2);
    sample.bgr.copyTo(frame(cv::Rect(offset, sample.bgr.size())));
    for (auto& p : sample.target) p += cv::Point2f(offset);
    sample.bgr = frame;
}

void report(const char* group, const Counts& c, double seconds = 0) {
    std::cout << "  \"" << group << "\": {\"correct\": " << c[Correct] << ", \"unknown\": " << c[Unknown]
              << ", \"miss\": " << c[Miss] << ", \"wrong\": " << c[Wrong];
    if (seconds > 0) {
        const int count = c[Correct] + c[Unknown] + c[Miss] + c[Wrong];
        std::cout << ", \"seconds\": " << seconds << ", \"fps\": " << count / seconds;
    }
    std::cout << "},\n";
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const bool benchmark = argc == 3 && std::string(argv[2]) == "--benchmark-720p";
        if (argc != 2 && !benchmark)
            throw std::runtime_error("Usage: armor27_stress directory-with-95-to-100.png [--benchmark-720p]");
        using Clock = std::chrono::steady_clock;
        cv::Mat frame;
        if (benchmark) frame = cv::Mat(720, 1280, CV_8UC3, cv::Scalar::all(24));
        std::array<double, conditions.size()> times{};
        std::array<Counts, labels.size()> byLabel{};
        constexpr int warmup = 8;
        bool warmed = false;
        Detector detector;
        const Classifier classifier;
        cv::RNG rng(2027);
        constexpr int repeats = 24;
        std::array<Counts, conditions.size()> results{};
        Counts total{};
        int rejected = 0, accepted = 0;
        for (int page = 0; page < 6; ++page) {
            const auto file = std::filesystem::path(argv[1]) / (std::to_string(95 + page) + ".png");
            const auto sheet = cv::imread(file.string(), cv::IMREAD_COLOR);
            if (sheet.size() != cv::Size(596, 842))
                throw std::runtime_error("Expected 596 x 842 manual page: " + file.string());
            auto real = detector.detect(sheet);
            std::sort(real.begin(), real.end(), [](const auto& a, const auto& b) {
                return a.box[0].y < b.box[0].y;
            });
            for (int j = 0; j < 2; ++j) {
                const int id = 2 * page + j;
                const auto color = id < 6 ? Color::Red : Color::Blue;
                const auto label = labels[id % 6];
                if (real.size() != 2 || real[j].color != color || real[j].label != label)
                    throw std::runtime_error("Unexpected manual labels: " + file.string());
                if (real[j].points.size() != 4)
                    throw std::runtime_error("Missing LED rim points: " + file.string());
                const auto r = bounds[id];
                const auto crop = classifier.classify(sheet(r));
                if (!crop || crop->color != color || crop->label != label)
                    throw std::runtime_error("Unexpected crop label on manual page " + file.string());
                const auto panel = sheet(cv::Rect(r.x - 12, r.y - 12, r.width + 24, r.height + 24));
                for (size_t i = 0; i < conditions.size(); ++i) {
                    for (int k = 0; k < repeats; ++k) {
                        auto sample = distort(panel, conditions[i], rng);
                        if (benchmark) {
                            centerOnFrame(sample, frame);
                            if (!warmed) {
                                for (int w = 0; w < warmup; ++w) detector.detect(sample.bgr);
                                warmed = true;
                            }
                        }
                        const auto start = Clock::now();
                        const auto plates = detector.detect(sample.bgr);
                        const auto end = Clock::now();
                        if (benchmark) times[i] += std::chrono::duration<double>(end - start).count();
                        const auto result = evaluate(plates, sample.target, color, label);
                        ++byLabel[id % labels.size()][result];
                        ++results[i][result];
                        ++total[result];
                    }
                }
                for (int k = 0; k < 2 * repeats; ++k) {
                    auto sample = distort(distractor(panel, color, (id + k) % 8), "negative", rng);
                    if (benchmark) centerOnFrame(sample, frame);
                    auto plates = detector.detect(sample.bgr);
                    const bool typed = std::any_of(plates.begin(), plates.end(), [](const Plate& p) {
                        return p.label != Label::Unknown;
                    });
                    if (typed) ++accepted;
                    else ++rejected;
                }
            }
        }
        std::cout << "{\n";
        if (benchmark) {
            std::cout << "  \"resolution\": [1280, 720], \"warmup_frames\": " << warmup
                      << ", \"opencv\": \"" << CV_VERSION << "\", \"opencv_threads\": " << cv::getNumThreads() << ",\n";
            for (size_t i = 0; i < labels.size(); ++i) report(toString(labels[i]), byLabel[i]);
        }
        for (size_t i = 0; i < conditions.size(); ++i) report(conditions[i], results[i], times[i]);
        report("positive", total);
        std::cout << "  \"negative\": {\"rejected\": " << rejected << ", \"false_accept\": " << accepted << "}\n}\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

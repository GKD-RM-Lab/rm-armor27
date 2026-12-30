#include "armor27/detector.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

using namespace armor27;

namespace {
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

void checkPhoto(Detector& detector, const cv::Mat& photo) {
    auto image = photo.clone();
    const auto rows = detector.detect(image);
    require(cv::norm(photo, image, cv::NORM_INF) == 0, "Input changed");
    require(rows.size() == 1 && rows[0].color == Color::Red && rows[0].number() == 1 &&
            rows[0].label == Label::One && rows[0].score > 0.9f, "Red 1 recognition");
    require(detector.detect(image, Color::Blue).empty(), "Color filtering");
    const auto& plate = rows.front();
    const auto armors = detector.detectArmors(image);
    require(armors.size() == 1 && armors.front().points.size() == 4, "Missing four-point armor");
    const auto& armor = armors.front();
    require(armor.points == plate.points && armor.center == plate.center &&
            armor.name == plate.label && armor.color == plate.color &&
            armor.confidence == plate.score && armor.box.contains(armor.center), "Armor fields");
    require(armor.points[0].x < armor.points[1].x && armor.points[1].y < armor.points[2].y &&
            armor.points[2].x > armor.points[3].x && armor.points[3].y > armor.points[0].y,
            "Unexpected point order");
    require(detector.detect(image, Color::Red, false).front().points.empty(), "Disabled fit");
    auto bad = plate;
    std::swap(bad.box[2], bad.box[3]);
    require(!fitRimCorners(image, bad) && bad.points.empty(), "Crossed or stale points");
    const cv::Rect area(230, 275, 100, 100);
    const auto roi = detector.detectArmors(image(area));
    require(roi.size() == 1, "Missing ROI fit");
    for (int j = 0; j < 4; ++j)
        require(cv::norm(roi.front().points[j] + cv::Point2f(area.tl()) - plate.points[j]) < 0.1,
                "Wrong ROI coordinate system");
    drawPlates(image, rows);
    require(cv::norm(photo, image, cv::NORM_INF) > 0, "Empty visualization");

    // A view whose stride exceeds its width and whose panel meets the boundary.
    const auto crop = photo(cv::Rect(257, 309, 58, 53));
    const auto view = detector.detect(crop);
    const auto copy = detector.detect(crop.clone());
    require(view.size() == 1 && copy.size() == 1 && view[0].number() == 1 &&
            view[0].box == copy[0].box && std::abs(view[0].score - copy[0].score) < 1e-5,
            "Submatrix coordinates or border handling");
}

void checkCornerLinks() {
    Plate plate{Color::Red, Label::Three, 1, {{{12, 40}, {152, 40}, {152, 132}, {12, 132}}}};
    plate.points = {{32, 56}, {124, 48}, {136, 108}, {28, 120}};
    cv::Mat image = cv::Mat::zeros(144, 168, CV_8UC3);
    drawPlates(image, {plate});
    // Probe away from the dots and diagonal crossing so each of the six lines is independent.
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            const cv::Point sample = (plate.points[i] * 3 + plate.points[j]) * 0.25f;
            const auto pixel = image.at<cv::Vec3b>(sample);
            require(pixel[1] > 40 && pixel[0] > pixel[2], "Missing link between fitted corners");
            if (j == i + 2) require(pixel[1] < 140, "Opaque diagonal obscures the glyph");
        }
    }
    require(image.at<cv::Vec3b>(40, 80)[1] == 0, "Duplicate candidate box over fitted rim");
    // These coordinates all round to the original integer positions. The
    // rasterizer should still resolve the fractional movement of the top edge.
    cv::Mat moved = cv::Mat::zeros(image.size(), image.type());
    for (auto& point : plate.points) point.y += 0.375f;
    drawPlates(moved, {plate});
    const cv::Rect top(60, 48, 30, 10);
    require(cv::norm(moved(top), image(top), cv::NORM_INF) > 10, "Rounded subpixel overlay");
    plate.points.clear();
    image.setTo(0);
    drawPlates(image, {plate});
    require(image.at<cv::Vec3b>(40, 80)[1] > 150 && cv::norm(image(cv::Rect(20, 48, 120, 76)),
            cv::NORM_INF) == 0, "Missing fit should show only the candidate box and label");
}

void checkStabilization() {
    const cv::Size size(640, 480);
    auto panel = [&](float x) {
        Plate p{Color::Red, Label::Three, .95f, {}};
        p.points = {{x - 25, 80}, {x + 25, 80}, {x + 25, 120}, {x - 25, 120}};
        p.center = {x, 100};
        p.center_norm = {x / size.width, 100.f / size.height};
        p.fit_rms_px = .6f;
        p.min_inliers = 36;
        return p;
    };
    CornerStabilizer filter;
    std::vector<Plate> frames{panel(100), panel(300)};
    filter.update(frames, size);
    frames = {panel(300.08f), panel(99.92f)};
    filter.update(frames, size);
    require(frames[0].points == panel(300).points && frames[1].points == panel(100).points,
            "Stationary panels drifted or swapped when detection order changed");
    require(frames[0].center == panel(300).center && frames[0].center_norm == panel(300).center_norm,
            "Filtered center is inconsistent");
    for (int i = 1; i <= 8; ++i) {
        frames = {panel(100.f + 8 * i)};
        filter.update(frames, size);
        require(std::abs(frames[0].center.x - (100 + 8 * i)) < .25f, "Lag during translation");
    }
    for (int i = 0; i < 4; ++i) {
        frames = {panel(164)};
        filter.update(frames, size);
        require(std::abs(frames[0].center.x - 164) < .25f, "Overshoot after stopping");
    }
    // Missing measurements, explicit resets and stream changes must start fresh.
    auto fresh = [&](Plate plate, cv::Size resolution) {
        frames = {plate};
        filter.update(frames, resolution);
        require(frames.front().points == plate.points, "Stale geometry after discontinuity");
    };
    auto missing = panel(164);
    missing.points.clear();
    fresh(missing, size);
    fresh(panel(164.1f), size);
    frames.clear();
    filter.update(frames, size);
    fresh(panel(164), size);
    filter.reset();
    fresh(panel(164.1f), size);
    auto other = panel(164);
    other.color = Color::Blue;
    fresh(other, size);
    other = panel(164.1f);
    other.color = Color::Blue;
    other.label = Label::One;
    fresh(other, size);
    other = panel(164);
    other.color = Color::Blue;
    other.label = Label::One;
    fresh(other, {800, 600});
    // Neither one-to-many nor many-to-one matches may transfer history.
    fresh(panel(100), size);
    frames = {panel(100.08f), panel(106)};
    filter.update(frames, size);
    require(frames[0].points == panel(100.08f).points && frames[1].points == panel(106).points,
            "Ambiguous split reused a prior plate");
    fresh(panel(100), size);
}

void checkShadows(Detector& detector, const cv::Mat& photo) {
    // A bright panel must not hide a second panel of the same color.
    for (auto color : {Color::Red, Color::Blue}) {
        cv::Mat chip = photo(cv::Rect(246, 299, 83, 73)).clone();
        if (color == Color::Blue) cv::cvtColor(chip, chip, cv::COLOR_BGR2RGB);
        for (double gain : {0.18, 0.20, 0.24, 0.258, 0.27})
        for (int shift = 0; shift < 16; ++shift) {
            cv::Mat scene(135, 259, CV_8UC3, cv::Scalar::all(13));
            const cv::Point pos(shift, 2 * shift);
            chip.convertTo(scene(cv::Rect(pos, chip.size())), CV_8U, gain);
            chip.copyTo(scene(cv::Rect(145, 42, chip.cols, chip.rows)));
            const auto plates = detector.detect(scene);
            require(plates.size() == 2, "Bright panel hid a dim panel");
            int dim = 0;
            for (const auto& p : plates) {
                require(p.color == color && p.label == Label::One && p.points.size() == 4,
                        "Mixed exposure lost color, number or corners");
                dim += cv::norm(p.center - cv::Point2f(pos) - cv::Point2f(40, 38)) < 3;
            }
            require(dim == 1, "Dim panel missing or duplicated");
        }
    }
}

void checkColors(Detector& detector, const cv::Mat& photo) {
    const auto patch = photo(cv::Rect(246, 299, 83, 73));
    cv::Mat image = cv::Mat::zeros(157, 240, CV_8UC3);
    patch.copyTo(image(cv::Rect(5, 25, 83, 73)));
    cv::cvtColor(patch, image(cv::Rect(105, 60, 83, 73)), cv::COLOR_BGR2RGB);
    const auto both = detector.detect(image);
    require(both.size() == 2, "Expected two teams");
    for (int i = 0; i < 2; ++i) {
        const Color color = i ? Color::Blue : Color::Red;
        const auto one = detector.detect(image, color);
        require(one.size() == 1 && one[0].color == color && one[0].number() == 1 &&
                both[i].color == color && both[i].box == one[0].box, "Single-color detection");
        require(one[0].points.size() == 4 && both[i].points == one[0].points, "Team rim fit");
        cv::Point2f center{};
        for (const auto& p : one[0].box) center += p * 0.25f;
        require(cv::norm(center - cv::Point2f(i ? 145 : 45, i ? 96 : 61)) < 3,
                "Mask crop offset");
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2, "Pass the red 1 sample path");
        Detector detector;
        const auto photo = cv::imread(argv[1]);
        require(!photo.empty(), "Photo failed to load");
        checkPhoto(detector, photo);
        checkCornerLinks();
        checkStabilization();
        checkColors(detector, photo);
        checkShadows(detector, photo);
        for (const auto& bad : {cv::Mat(), cv::Mat(3, 4, CV_8U), cv::Mat(3, 4, CV_32FC3)}) {
            try {
                detector.detect(bad);
                throw std::runtime_error("Accepted an invalid frame");
            } catch (const std::invalid_argument&) {}
        }
        for (const auto& ink : {cv::Scalar(), cv::Scalar(0, 0, 53), cv::Scalar(255, 0, 0)})
            require(detector.detect(cv::Mat(125, 217, CV_8UC3, ink)).empty(), "Solid input");
        require(Plate{Color::Blue, Label::Sentry, 1, {}}.number() == 7, "Sentry number");
        for (const auto label : {Label::Base, Label::Outpost, Label::Unknown})
            require(!Plate{Color::Red, label, 1, {}}.number(), "Unexpected robot number");
        checkPhoto(detector, photo);  // Reallocate scratch space after changing resolution.
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

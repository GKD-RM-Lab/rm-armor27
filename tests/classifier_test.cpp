#include "armor27/classifier.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace {
using namespace armor27;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void checkOne(const std::optional<Plate>& p, Color color, const Corners& box) {
    require(p && p->color == color && p->label == Label::One && p->number() == 1 &&
            p->score > 0.9f && p->box == box, "Expected one with original coordinates");
}

template<typename Call>
void expectInvalid(Call call) {
    try {
        call();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Expected invalid_argument");
}

void checkImage(const Classifier& model, const cv::Mat& image, Color team) {
    const auto original = image.clone();
    const auto other = team == Color::Red ? Color::Blue : Color::Red;
    const Corners quad{{{258.25f, 309}, {315, 311}, {314, 362}, {257, 360}}};
    checkOne(model.classify(image, quad), team, quad);
    checkOne(model.classify(image, quad, team), team, quad);
    require(!model.classify(image, quad, other), "Wrong team passed");

    const auto view = image(cv::Rect(257, 309, 59, 54));
    const Corners local{{{0, 0}, {58, 0}, {58, 53}, {0, 53}}};
    require(!view.isContinuous(), "Expected strided input");
    const auto roi = model.classify(view);
    const auto copy = model.classify(view.clone(), team);
    checkOne(roi, team, local);
    checkOne(copy, team, local);
    require(std::abs(roi->score - copy->score) < 1e-5f, "Strided crop changed score");
    require(!model.classify(view, other), "Crop team mismatch");
    cv::Mat normalized;
    cv::resize(view, normalized, {64, 64});
    checkOne(model.classify(normalized), team, Corners{{{0, 0}, {63, 0}, {63, 63}, {0, 63}}});
    require(cv::norm(original, image, cv::NORM_INF) == 0, "Input changed");
}
}  // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2, "Pass the red 1 sample path");
        const Classifier model;
        const auto image = cv::imread(argv[1]);
        require(!image.empty(), "Failed to load photo");
        checkImage(model, image, Color::Red);
        cv::Mat blue;
        cv::cvtColor(image, blue, cv::COLOR_BGR2RGB);
        checkImage(model, blue, Color::Blue);
        for (const auto& bad : {cv::Mat(), cv::Mat(32, 32, CV_8U), cv::Mat(32, 32, CV_32FC3)})
            expectInvalid([&] { model.classify(bad); });
        expectInvalid([&] { model.classify(image, static_cast<Color>(42)); });
        for (const auto& ink : {cv::Scalar(), cv::Scalar(0, 0, 255), cv::Scalar(255, 0, 0)})
            require(!model.classify(cv::Mat(64, 64, CV_8UC3, ink)), "Accepted a flat patch");
        cv::Mat mixed = image(cv::Rect(257, 309, 59, 54)).clone();
        cv::rectangle(mixed, {0, 0, mixed.cols, mixed.rows}, {255, 0, 0}, 2);
        require(!model.classify(mixed), "Accepted two conflicting rims");
        require(!model.classify(image(cv::Rect(257, 309, 1, 54))), "Accepted degenerate crop");
        const cv::Point2f a(258, 309), b(315, 311), c(314, 362), d(257, 360);
        const cv::Point2f nan(std::numeric_limits<float>::quiet_NaN(), 0);
        for (const auto& bad : {Corners{a, a, c, d}, Corners{a, c, b, d}, Corners{a, d, c, b},
                                Corners{c, d, a, b}, Corners{nan, b, c, d}})
            require(!model.classify(image, bad), "Accepted invalid corners");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

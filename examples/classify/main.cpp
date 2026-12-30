#include <armor27/classifier.hpp>

#include <cmath>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>

#include <opencv2/imgcodecs.hpp>

namespace {
float coordinate(const std::string& value) {
    std::size_t end = 0;
    const float x = std::stof(value, &end);
    if (end != value.size() || !std::isfinite(x))
        throw std::invalid_argument("Expected a finite pixel coordinate");
    return x;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2 && argc != 10)
            throw std::invalid_argument(std::string("Usage: ") + argv[0] +
                                        " IMAGE [x0 y0 x1 y1 x2 y2 x3 y3]");
        const cv::Mat image = cv::imread(argv[1], cv::IMREAD_COLOR);
        if (image.empty()) throw std::runtime_error("Failed to read image");

        const armor27::Classifier classifier;
        std::optional<armor27::Plate> plate;
        if (argc == 2) {
            plate = classifier.classify(image);  // One tightly cropped panel.
        } else {
            armor27::Corners corners;
            for (int i = 0; i < 4; ++i)
                corners[i] = {coordinate(argv[2 + 2 * i]), coordinate(argv[3 + 2 * i])};
            plate = classifier.classify(image, corners);
        }
        if (!plate) {
            std::cout << "no_match\n";
            return 2;
        }
        std::cout << armor27::toString(plate->color) << ' ' << armor27::toString(plate->label);
        if (const auto number = plate->number()) std::cout << " number=" << *number;
        std::cout << " score=" << plate->score << '\n';
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

#pragma once

#include <filesystem>
#include <string>

#include "armor27/detector.hpp"

struct Options {
    std::filesystem::path source, output, preview;
    armor27::Color color = armor27::Color::Both;
    armor27::CornerMode mode = armor27::CornerMode::Stabilized;
    bool benchmark = false;
    cv::Size bayer{};
};

void benchmark(const Options& options);

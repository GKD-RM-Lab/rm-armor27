#include "features.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

#include <opencv2/imgcodecs.hpp>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::invalid_argument("Usage: armor27_templates PAGES NEW_FILE.f32");
        const fs::path folder = argv[1], output = argv[2];
        if (output.extension() != ".f32" || fs::exists(output))
            throw std::invalid_argument("Choose an unused .f32 output file");
        // Outer LED corners on the 72 dpi V1.1.0 pages, in red, blue and class order.
        // x0, y0, x1, y1 are inclusive pixel coordinates, not rectangle dimensions.
        // Keep a one-pixel vertical margin on the red outpost to avoid clipping
        // its LED peaks when different renderers round the page boundaries.
        constexpr int corners[12][4] = {
            {170, 164, 424, 386}, {169, 487, 425, 713}, {165, 114, 428, 346},
            {163, 448, 431, 685}, {163, 115, 431, 350}, {163, 452, 430, 688},
            {170, 117, 424, 342}, {165, 461, 428, 693}, {167, 118, 425, 345},
            {167, 465, 426, 695}, {168, 118, 424, 343}, {173, 462, 422, 682}
        };
        std::vector<unsigned char> bytes;
        for (int page = 0; page < 6; ++page) {
            const auto file = folder / (std::to_string(95 + page) + ".png");
            const auto sheet = cv::imread(file.string(), cv::IMREAD_COLOR);
            if (sheet.size() != cv::Size(596, 842))
                throw std::runtime_error("Expected 596 x 842 manual page: " + file.string());
            const auto team = page < 3 ? armor27::Color::Red : armor27::Color::Blue;
            for (int j = 0; j < 2; ++j) {
                const auto& r = corners[2 * page + j];
                const float x = r[0], y = r[1], u = r[2], v = r[3];
                const std::array<cv::Point2f, 4> box{{{x, y}, {u, y}, {u, v}, {x, v}}};
                auto feature = armor27::detail::referenceFeature(sheet, team, box);
                for (auto it = feature.begin<float>(); it != feature.end<float>(); ++it) {
                    std::uint32_t word;
                    std::memcpy(&word, &*it, sizeof(word));
                    for (int shift = 0; shift < 32; shift += 8)
                        bytes.push_back(static_cast<unsigned char>(word >> shift));
                }
            }
        }
        if (bytes.size() != 101568) throw std::runtime_error("Unexpected reference dimensions");
        if (output.has_parent_path()) fs::create_directories(output.parent_path());
        std::ofstream file;
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.open(output, std::ios::binary);
        file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        file.close();
        std::cout << "Wrote 12 float32 templates to " << output << '\n';
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

#include "options.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>

namespace {
namespace fs = std::filesystem;

const char* usage =
    "Usage: armor27_cli VIDEO [--color both|red|blue]\n"
    "       armor27_cli VIDEO [-o FILE.jsonl|-] [--preview FILE.mp4|FILE.avi] [--color COLOR]\n"
    "       armor27_cli VIDEO --benchmark [--color COLOR] [--bayer WIDTH HEIGHT]\n"
    "       armor27_cli IMAGE [-o FILE.jsonl|-] [--preview FILE.png] [--color COLOR]\n\n"
    "A video alone creates outputs/<video-name>/annotated.mp4 and detections.jsonl\n"
    "beside the input. Repeated runs use a numbered folder. Video output is silent.\n"
    "points contains TL, TR, BR, BL in input pixels, or [] if the rim fit failed.\n"
    "Video corners are stabilized by default. Use --raw-corners for independent fits.\n"
    "With explicit file options, only requested files are written. Use -o - for stdout.\n";

Options parse(int argc, char** argv) {
    if (argc < 2) throw std::invalid_argument(usage);
    Options o;
    o.source = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string key = argv[i];
        auto value = [&]() -> std::string {
            if (++i == argc) throw std::invalid_argument("Missing value for " + key);
            return argv[i];
        };
        if (key == "--color") {
            const auto color = value();
            if (color == "red") o.color = armor27::Color::Red;
            else if (color == "blue") o.color = armor27::Color::Blue;
            else if (color == "both") o.color = armor27::Color::Both;
            else throw std::invalid_argument("Expected --color both, red or blue");
        } else if (key == "--output" || key == "-o") {
            o.output = value();
            if (o.output.empty()) throw std::invalid_argument("Missing JSONL path");
        } else if (key == "--preview") {
            o.preview = value();
            if (o.preview.empty()) throw std::invalid_argument("Missing preview path");
        } else if (key == "--benchmark") {
            o.benchmark = true;
        } else if (key == "--raw-corners") {
            o.mode = armor27::CornerMode::SingleFrame;
        } else if (key == "--bayer") {
            const auto dimension = [](const std::string& s) {
                size_t end = 0;
                const auto n = std::stoi(s, &end);
                if (end != s.size() || n < 4)
                    throw std::invalid_argument("Bayer dimensions must be integers of at least 4");
                return n;
            };
            o.bayer.width = dimension(value());
            o.bayer.height = dimension(value());
        } else {
            throw std::invalid_argument("Unknown option " + key);
        }
    }
    if (!fs::is_regular_file(o.source)) throw std::invalid_argument("Input file not found");
    if (!o.bayer.empty() && !o.benchmark) throw std::invalid_argument("--bayer requires --benchmark");
    if (o.benchmark && (!o.output.empty() || !o.preview.empty()))
        throw std::invalid_argument("Benchmarks do not write JSONL or previews");
    return o;
}

void prepareOutput(const fs::path& path, const fs::path& source, const std::string& extension) {
    if (path.empty()) return;
    auto ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
    if (ext != extension) throw std::invalid_argument("Expected output ending in " + extension);
    if (fs::exists(path) && fs::equivalent(source, path))
        throw std::invalid_argument("Input and output must be distinct");
    if (path.has_parent_path()) fs::create_directories(path.parent_path());
}

void writePoint(std::ostream& out, cv::Point2f p) {
    out << '[' << p.x << ',' << p.y << ']';
}

void jsonLine(std::ostream& out, int index, const std::vector<armor27::Plate>& plates) {
    out << "{\"frame\":" << index << ",\"plates\":[";
    bool first = true;
    for (const auto& p : plates) {
        if (!first) out << ',';
        first = false;
        out << "{\"color\":\"" << toString(p.color) << "\",\"name\":\"" << toString(p.label)
            << "\",\"number\":";
        if (const auto n = p.number()) out << *n;
        else out << "null";
        out << ",\"score\":" << std::fixed << std::setprecision(3) << p.score << ",\"box\":[";
        for (size_t i = 0; i < p.box.size(); ++i) {
            if (i) out << ',';
            out << '[' << cvRound(p.box[i].x) << ',' << cvRound(p.box[i].y) << ']';
        }
        out << "],\"points\":[";
        for (size_t i = 0; i < p.points.size(); ++i) {
            if (i) out << ',';
            writePoint(out, p.points[i]);
        }
        out << ']';
        if (p.points.size() == 4) {
            out << ",\"center\":";
            writePoint(out, p.center);
            out << ",\"center_norm\":" << std::setprecision(6);
            writePoint(out, p.center_norm);
            out << ",\"fit_rms_px\":" << std::setprecision(3) << p.fit_rms_px
                << ",\"min_inliers\":" << p.min_inliers;
        }
        out << '}';
    }
    out << "]}\n";
}

// Claim a fresh directory for the pair, even if two runs start simultaneously.
void chooseVideoOutputs(Options& o) {
    const auto root = o.source.parent_path() / "outputs";
    fs::create_directories(root);
    auto stem = o.source.stem();
    if (stem.empty() || stem == "." || stem == "..") stem = "video";
    for (std::size_t n = 1; ; ++n) {
        auto dir = root / stem;
        if (n > 1) dir += "-" + std::to_string(n);
        if (fs::exists(dir) || !fs::create_directory(dir)) continue;
        o.preview = dir / "annotated.mp4";
        o.output = dir / "detections.jsonl";
        return;
    }
}

void run(Options o) {
    cv::VideoCapture cap;
    cv::Mat image;
    const bool still = cv::haveImageReader(o.source.string());
    armor27::Detector detector(still ? armor27::CornerMode::SingleFrame : o.mode);
    if (still) image = cv::imread(o.source.string(), cv::IMREAD_COLOR);
    else if (cap.open(o.source.string())) cap.read(image);
    if (image.empty()) throw std::runtime_error("Cannot decode input");

    const bool automatic = !still && o.output.empty() && o.preview.empty();
    if (automatic) chooseVideoOutputs(o);
    if (o.output == "-") o.output.clear();
    prepareOutput(o.output, o.source, ".jsonl");
    const bool lossless = !still && o.preview.extension() == ".avi";
    prepareOutput(o.preview, o.source, still ? ".png" : (lossless ? ".avi" : ".mp4"));
    if (fs::exists(o.preview) && fs::exists(o.output) && fs::equivalent(o.output, o.preview))
        throw std::invalid_argument("Output files must be distinct");
    cv::VideoWriter writer;
    if (!still && !o.preview.empty()) {
        const double rate = cap.get(cv::CAP_PROP_FPS);
        const int codec = lossless ? cv::VideoWriter::fourcc('F', 'F', 'V', '1')
                                   : cv::VideoWriter::fourcc('m', 'p', '4', 'v');
        if (!writer.open(o.preview.string(), codec,
                         std::isfinite(rate) && rate > 0 ? rate : 30, image.size()))
            throw std::runtime_error("Cannot open preview file");
    }
    std::ofstream file;
    if (!o.output.empty()) {
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.open(o.output);
    }
    std::ostream& out = file.is_open() ? file : std::cout;
    if (automatic) {
        std::cerr << "Video   " << o.preview.string() << '\n'
                  << "JSONL   " << o.output.string() << '\n';
    }
    int index = 0;
    std::size_t candidates = 0, classified = 0, fitted = 0;
    do {
        auto plates = detector.detect(image, o.color);
        jsonLine(out, index++, plates);
        if (automatic) {
            candidates += plates.size();
            for (const auto& plate : plates) {
                classified += plate.label != armor27::Label::Unknown;
                fitted += plate.points.size() == 4;
            }
            if (index % 100 == 0) std::cerr << "\rProcessed " << index << " frames";
        }
        if (!o.preview.empty()) {
            armor27::drawPlates(image, plates);
            if (still) {
                if (!cv::imwrite(o.preview.string(), image))
                    throw std::runtime_error("Cannot write preview image");
            } else {
                writer.write(image);
            }
        }
    } while (!still && cap.read(image));
    out.flush();
    if (!out) throw std::runtime_error("Cannot write results");
    if (file.is_open()) file.close();
    if (writer.isOpened()) {
        writer.release();
        if (!fs::is_regular_file(o.preview) || fs::file_size(o.preview) == 0)
            throw std::runtime_error("Cannot write annotated video");
    }
    if (automatic) {
        std::cerr << "\rProcessed " << index << " frames, " << candidates << " candidates, "
                  << classified << " classified, " << candidates - classified << " unknown, "
                  << fitted << " with four corners\n";
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--help") {
            std::cout << usage;
            return 0;
        }
        const auto options = parse(argc, argv);
        if (options.benchmark) benchmark(options);
        else run(options);
    } catch (const std::exception& e) {
        std::cerr << "armor27: " << e.what() << '\n';
        return 1;
    }
}

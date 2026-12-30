#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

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
}
}  // namespace

int main(int argc, char** argv) {
    int frame = 0;
    size_t boxes = 0, threes = 0, unknown = 0, withThree = 0, withTwo = 0;
    try {
        require(argc == 3 || argc == 4,
                "Usage: armor27_check reference.jsonl actual.jsonl [annotated-red-3.mp4]");
        std::ifstream reference(argv[1]), actual(argv[2]);
        require(reference && actual, "Unable to open JSONL input");
        std::string a, b;
        for (; std::getline(reference, a); ++frame) {
            require(bool(std::getline(actual, b)), "Missing frame");
            const auto ref = parse(a), row = parse(b);
            require(row["frame"].isInt() && int(ref["frame"]) == frame && int(row["frame"]) == frame,
                    "Invalid frame index");
            const auto expected = ref["plates"], plates = row["plates"];
            require(plates.isSeq() && expected.size() == plates.size(), "Candidate count changed");
            int count = 0;
            for (int j = 0; j < int(plates.size()); ++j) {
                compare(expected[j], plates[j]);
                count += plates[j]["name"].string() == "three" && plates[j]["color"].string() == "red";
                unknown += plates[j]["name"].string() == "unknown";
            }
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
                  << ",\n  \"other_typed_boxes\": " << boxes - threes - unknown << "\n}\n";
    } catch (const std::exception& e) {
        std::cerr << "Frame " << frame << ": " << e.what() << '\n';
        return 1;
    }
}

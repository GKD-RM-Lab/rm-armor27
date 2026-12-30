# C++ 接口

[返回视频识别器首页](../README.md) · [实验与复现](evaluation.md)

只需处理视频时，直接运行 `armor27_cli 视频文件` 即可。以下接口用于在自己的 C++ 程序里处理已经解码的图像。

## 单独使用分类器

把本仓库放在 `third_party/rm-armor27`，将 `app` 换成已有的 CMake 目标名。`EXCLUDE_FROM_ALL` 让构建只包含目标依赖的代码。分类器只需要 OpenCV `core` 和 `imgproc`，图案模板已编入库。

```cmake
add_subdirectory(third_party/rm-armor27 EXCLUDE_FROM_ALL)
target_link_libraries(app PRIVATE armor27::classifier)
```

```cpp
#include <armor27/classifier.hpp>
#include <iostream>

// 在循环外创建并复用 classifier。示例坐标来自 examples/red-1.png。
void process(const armor27::Classifier& classifier, const cv::Mat& frame) {
    const armor27::Corners corners{{{258, 309}, {315, 311}, {314, 362}, {257, 360}}};
    const auto plate = classifier.classify(frame, corners);
    // 已有紧裁图时，把上一行换成下面这行。
    // const auto plate = classifier.classify(frame(cv::Rect(257, 309, 59, 54)));
    if (!plate) return;
    std::cout << armor27::toString(plate->color) << ' ' << armor27::toString(plate->label);
    if (const auto number = plate->number()) std::cout << " number=" << *number;
    std::cout << " score=" << plate->score << '\n';
}
```

- 输入为非空 `CV_8UC3` BGR 图像。裁图要紧贴单块装甲板，保留彩色灯框和内部图案。只截数字会丢失颜色和校正依据。`cv::Mat` 子区域可直接传入，无需 `clone()`。
- 四点按**左上、右上、右下、左下**排列，使用外灯框的浮点像素坐标。裁图模式的 `box` 相对裁图，四点模式返回传入的原图坐标。两种模式都跳过全图搜索。
- 默认根据灯框判断红蓝。已知目标颜色时可在最后传入 `armor27::Color::Red` 或 `armor27::Color::Blue`。无效四边形、颜色不符、灯框或对比度不足时返回 `std::nullopt`。图像为空、格式错误或颜色枚举非法会抛出 `std::invalid_argument`。
- 返回值为 `std::optional<armor27::Plate>`。有候选板时读 `plate->label`，其中 `armor27::Label::Unknown` 表示图案暂时无法确认。`plate->number()` 只为数字和哨兵返回编号，基地和前哨站用 `label` 区分。

[公共接口](../include/armor27/classifier.hpp) · [可独立构建的完整示例](../examples/classify) · [分类实现](../src/classifier.cpp)

### 只编译分类器

要在另一个项目中通过 `find_package` 接入，可以先在仓库根目录编译并安装到自选目录。使用新的构建目录时，下面的选项默认关闭整帧检测、命令行工具和测试。

```bash
cmake -S . -B build/lean -DCMAKE_BUILD_TYPE=Release -DARMOR27_CLASSIFIER_ONLY=ON
cmake --build build/lean -j
cmake --install build/lean --prefix "$PWD/build/sdk"
```

在接入项目中设置 `-DCMAKE_PREFIX_PATH=/path/to/sdk`，并在 `CMakeLists.txt` 里链接分类器。

```cmake
find_package(armor27 CONFIG REQUIRED COMPONENTS classifier)
target_link_libraries(app PRIVATE armor27::classifier)
```

仓库提供一个独立的示例工程，可用刚安装的库编译。示例用 OpenCV `imgcodecs` 读图。

```bash
cmake -S examples/classify -B build/demo -DCMAKE_PREFIX_PATH="$PWD/build/sdk"
cmake --build build/demo -j
./build/demo/classify_panel examples/red-1-crop.png
```

## 整帧检测

需要在整帧里自动找出多块装甲板时，使用默认构建配置和 `armor27::armor27`，其中已经包含分类器。

```cmake
add_subdirectory(third_party/rm-armor27 EXCLUDE_FROM_ALL)
target_link_libraries(app PRIVATE armor27::armor27)
```

```cpp
#include <armor27/detector.hpp>
#include <iostream>

void process(armor27::Detector& detector, const cv::Mat& frame) {
    // frame 是解码得到的 CV_8UC3 BGR 图像。
    const auto plates = detector.detect(frame, armor27::Color::Red);
    for (const auto& plate : plates) {
        std::cout << armor27::toString(plate.label) << " " << plate.score << '\n';
    }
}
```

每个处理线程在循环外创建一个 `armor27::Detector` 并复用。`detect` 不修改输入，每帧独立判断。只搜蓝色时传 `armor27::Color::Blue`，省略颜色时同时搜索两方。需要可视化时调用 `armor27::drawPlates(frame, plates)`，它会在可写的图像上绘制标注。

每个 `Plate` 包含 `color`、`label`、`score` 和 `box`。`plate.number()` 返回 `std::optional<int>`。`box` 保留浮点坐标，导出 JSONL 时才取整。详见[接口定义](../include/armor27/detector.hpp)、[候选框检测](../src/detector.cpp)和[分类实现](../src/classifier.cpp)。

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

`detect` 不修改输入。只搜蓝色时传 `armor27::Color::Blue`，省略颜色时同时搜索两方。默认构造的 `armor27::Detector` 对每帧独立拟合，适合处理单张照片或无序图像。

### 连续视频的四点防抖

视频命令行默认开启防抖。C++ 接入时，为每路视频在循环外创建一个实例，按顺序传入每一帧。`detect` 和 `detectArmors` 共用同一份历史，每帧只选一个调用。

```cpp
armor27::Detector detector(armor27::CornerMode::Stabilized);
cv::Mat frame;
while (video.read(frame)) {
    const auto armors = detector.detectArmors(frame);
    // 对每块板使用 armor.points 解算 PnP。
}
detector.reset();  // 切换视频、跳帧或更换 ROI 时清空历史。
```

防抖只处理当帧拟合成功的四点，`points`、`center` 和 `center_norm` 同步更新。`fit_rms_px` 和 `min_inliers` 保留当前帧的原始拟合质量。帧序跳变时请主动重置。分辨率变化、关闭角点拟合或空检测帧会自动清除历史。快速变向时滤波可能引入短时偏差，已有外部滤波器时可用默认构造，命令行可加 `--raw-corners`。

如果自行调用 `fitRimCorners`，也可以在循环外创建 `armor27::CornerStabilizer filter`，每帧对完整的 `std::vector<armor27::Plate>` 调用一次 `filter.update(plates, frame.size())`，空列表也需传入。已使用 `CornerMode::Stabilized` 时无需重复过滤。

`armor27::drawPlates(frame, plates)` 直接在可写的图像上绘制标注。每块板的四个 `points` 用青色实线依次连成闭环，半透明线连接 `0–2` 和 `1–3`。未得到完整四点时只画白色 `box` 和类别标签。绘图不会修改传给 PnP 的像点。

每个 `Plate` 包含 `color`、`label`、`score`、`box` 和 `points`。`plate.number()` 返回 `std::optional<int>`。`box` 保留浮点坐标，导出 JSONL 时才取整。详见[接口定义](../include/armor27/detector.hpp)、[候选框检测](../src/detector.cpp)和[分类实现](../src/classifier.cpp)。

## 四角点与 PnP

需要可靠的四点集合时，每帧只调一次 `detector.detectArmors(frame)`，返回 `std::list<armor27::Armor>`。其中每个元素都有四个灯框交点，类别可能为 `Label::Unknown`。如果还需要无角点的分类结果，改用 `detector.detect(frame)`，在调用 PnP 前检查 `plate.points.size() == 4`。两种调用都会进行整帧检测。

| `Armor` 字段 | 类型和含义 |
| --- | --- |
| `points` | `std::vector<cv::Point2f>`，顺序为左上、右上、右下、左下，单位为输入图像像素 |
| `center`、`center_norm` | `cv::Point2f`，分别为四点均值和 `(center.x / cols, center.y / rows)` |
| `color`、`name`、`confidence` | 队色、类别和模板相似度。相似度无法当作概率使用 |
| `box` | `cv::Rect`，包围旋转候选框的轴对齐矩形。`Plate::box` 和视频 JSONL 的 `box` 仍保留四个外框顶点 |
| `fit_rms_px`、`min_inliers` | 各边内点合计的正交拟合残差 RMS 和最弱边内点数 |

坐标系与传入的 `cv::Mat` 一致。传整帧得到原图坐标。若传子图，先把 ROI 左上角偏移加回 `points` 再用整帧内参。`center_norm` 是相对图幅的位置，不能作去畸变后的相机坐标使用。只需要分类时可用 `detector.detect(frame, color, false)` 关闭拟合。独立的 `Classifier` 默认只做分类，链接完整库后可调用 `armor27::fitRimCorners(frame, plate)` 单独补做拟合。

### 物点与像点一一对应

以装甲板灯框中心为原点，正对装甲板时，物体坐标的正 Y 向左、正 Z 向上。设 `W` 为左右两条灯框中心线间距，`H` 为上下两条中心线间距，均用米。请实测这两个距离，外壳、受击区、灯框外沿和旧灯条尺寸都不能直接代入。

| 索引 | 图像位置 | 物体坐标 `(X, Y, Z)` |
| --- | --- | --- |
| 0 | 左上 | `(0, +W/2, +H/2)` |
| 1 | 右上 | `(0, -W/2, +H/2)` |
| 2 | 右下 | `(0, -W/2, -H/2)` |
| 3 | 左下 | `(0, +W/2, -H/2)` |

### 图像原点和模型原点

`armor.points` 以输入图像左上角为原点，直接对应相机内参中的主点 `(cx, cy)`。`tvec_m` 描述三维模型原点，也就是灯框中心在相机坐标系中的位置。斜视时，四个像素角点的均值 `armor.center` 一般不等于三维中心在图像上的投影。需要精确的中心像素时，可用所选位姿、内参和畸变参数将物点 `(0, 0, 0)` 投影回图像。

若将所有像点平移为 `(u - dx, v - dy)`，主点也要同步改为 `(cx - dx, cy - dy)`，焦距和畸变系数保持不变。以四点均值为二维原点时，`dx`、`dy` 就是 `armor.center.x`、`armor.center.y`。直接使用整帧像点即可省去这一步。[坐标测试](../tests/corners_test.cpp)用同一个倾斜目标验证了两种输入求出的三维中心一致。

以[实拍第 0 帧](corners.png)为例，左上角为 `(559.752, 469.367)`，四点均值为 `(588.758, 495.573)`。若把均值移到原点，左上角变为 `(-29.006, -26.206)`。像点和主点都减去同一个偏移后，投影公式中的 `u - cx` 和 `v - cy` 保持不变。只移动四个像点会丢掉板在整幅图中的位置信息。

[示例头文件](../examples/pnp.hpp)可直接复制到应用里，使用时再链接 `opencv_calib3d`。`camera_matrix` 和 `distort_coeffs` 应来自当前分辨率和镜头的标定。已校正且采用新相机矩阵的画面请传入新内参和空畸变系数。

```cpp
#include <armor27/detector.hpp>
#include "pnp.hpp"
#include <iostream>

void process(armor27::Detector& detector, const cv::Mat& frame,
             const cv::Matx33d& camera_matrix, const cv::Mat& distort_coeffs,
             double width_m, double height_m) {
    for (const auto& armor : detector.detectArmors(frame)) {
        const auto poses = rim_pnp::solve(armor.points, camera_matrix, distort_coeffs,
                                          width_m, height_m);
        for (const auto& pose : poses) {
            std::cout << pose.tvec_m << "  rms_px=" << pose.reprojection_rms_px << '\n';
        }
    }
}
```

示例用 `SOLVEPNP_IPPE` 求解平面四点，过滤非有限值和角点落在相机后方的解，按重投影均方根误差从小到大返回。`tvec_m` 是灯框中心在相机系中的位置，`rvec` 把物体坐标旋转到相机坐标。若两个候选误差接近，单帧难以确定倾斜方向，应结合多帧一致性判断。不同规格的灯框需分别提供对应的实测尺寸。视频工具只写出二维坐标，不默认指定相机或装甲板尺寸。

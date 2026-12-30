# RoboMaster 2027 装甲板视频识别器 · HL

Code 是人工智能最早的形式，而人工智能也终将回归到 code。[Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/)
— Jiayi Weng

![Code 拳击 AlexNet，脚踢 Deep RL](image.png)

**输入一段视频，自动生成标注视频和逐帧识别记录。** 程序逐帧寻找装甲板，拟合灯框四角，标出红蓝颜色和类别，支持 **1、3、4、7 号（哨兵）、基地和前哨站**。无需预先裁图、提供检测框或下载模型。

[下载程序](https://github.com/ShengwenFu/rm-armor27/releases/latest) · [快速开始](#快速开始) · [实拍效果](#实拍效果) · [四角点与 PnP](#四角点与-pnp) · [视频处理速度](#视频处理速度) · [分场景准确率与帧率](#分场景准确率与帧率)

## 实拍效果

[![红方 3 号机器人旋转时的识别效果，青线连接拟合角点，白框表示四点不完整，问号表示类别未确定](docs/demo.gif)](results/red-3.mp4)

| 红 1 实拍照片 | 第 219 帧 · 两组四角点 | 第 37 帧 · 侧板未分类 |
| :---: | :---: | :---: |
| [![正面红色 1 号](docs/red-1-close.png)](results/red-1.png) | [![两块红 3 各自拟合出四个角点](docs/red-3-double.png)](results/red-3.mp4) | [![左侧读为红 3，右侧因图案不清显示问号](docs/red-3-unknown.png)](results/red-3.mp4) |

[实拍原片](examples/red-3.mp4)长 29.93 秒，1280 × 720，30 FPS。**898 帧中每帧都读到了红 3**，其中 431 帧同时读到两块。共检出 1,428 个候选框，1,329 个读为红 3，另有 99 个显示 `?`。
[完整标注视频](results/red-3.mp4) · [逐帧 JSONL](results/red-3.jsonl) · [视频统计](results/video.json) · [红 1 原图](examples/red-1.png)

## 四角点与 PnP

视频默认输出 `points`。黄色点标出左上角，沿青色轮廓顺时针依次为右上、右下、左下。两条半透明对角线连接相对的角点。四点不完整时只画白色候选框，保留类别标签。

下图给出第 0 帧的实际结果。坐标以输入图像左上角为原点，单位为像素，向右为正 x，向下为正 y。连线只用于显示，`points` 的顺序和数值保持不变。

![红 3 第 0 帧的四个灯框交点及原图像素坐标](docs/corners.png)

**视频默认开启四点防抖。** 标注视频与 JSONL 使用同一组坐标。程序分别处理整板平移、宽高方向和透视变化，静止时压住小幅摆动，运动时跟随当前帧。只使用当前及历史数据，无需等待后续帧。圆点和六条连线都以亚像素精度绘制。

灯框有倒角，程序拟合四条 LED 中心线，再求相邻直线的交点。反光让一条灯边出现两条亮带时，程序检查哪条更连续。若只有一条边较暗，程序会扩大沿边采样范围。边线证据不足时，记录保留类别并写入 `"points":[]`，不沿用旧点。例如第 356 帧两块板均读为红 3，只有左侧板给出四点。

**PnP 的三维原点在装甲板灯框中心。** 模型宽高取左右、上下灯条中心线之间的实测距离。二维输入 `armor.points` 保留原图像素坐标，与整帧标定的相机内参配套。`tvec` 给出板中心在相机坐标系中的位置。`box` 只表示候选范围。

- **实拍覆盖率**。898 帧每帧至少有一组四点，其中 128 帧有两组。按候选计，共有 1,026 / 1,428 块板通过拟合（71.85%）。
- **实拍稳定性**。低速段 93 组连续三帧中，角点在原图上偏离前后帧中间位置的距离 P95 为 **0.20 像素**。全片 926 组扣除整板平移后，角点偏差 P95 为 **0.72 像素**，没有一组超过 2 像素。原片缺少角点真值，这两项衡量短时抖动，急转也会影响读数。[统计方法](docs/evaluation.md#stability)
- **合成角点误差**来自 576 组已知投影的红蓝灯框。2,304 个交点平均误差 0.157 像素，P95 为 0.353 像素。实机测距精度还需用标定相机和实物验证。
- **运动与反光**。864 帧合成运动样本均输出四点。反光平行于灯边时，角点误差 P95 为 0.295 像素。反光斜穿灯边时增至 1.283 像素。另测 216 帧静止灯框，反光来回扫过时角点帧间位移 P95 为 0.041 像素。[分场景结果](docs/evaluation.md#motion)
- **弱光与缺边**。单条灯边相对背景的对比度降至原值的 14% 时，576 组有 551 组输出四点（95.66%），成功拟合的角点误差 P95 为 0.432 像素。另测整边缺失、缺边加噪声、黄光或青光替代灯边各 576 组，均未输出四点。

```cpp
// 在帧循环外为每一路视频创建一个实例。
armor27::Detector detector(armor27::CornerMode::Stabilized);
// 在帧循环内调用，切换视频或跳帧后先调用 detector.reset()。
for (const auto& armor : detector.detectArmors(frame)) {
    // std::vector<cv::Point2f>，固定为左上、右上、右下、左下。
    cv::Vec3d rvec, tvec;
    if (!cv::solvePnP(object_points, armor.points, camera_matrix, distort_coeffs,
                      rvec, tvec, false, cv::SOLVEPNP_IPPE)) continue;
    // 使用前检查深度和重投影误差，平面目标还可能存在双解。
}
```

[物点顺序和 C++ 接入](docs/cpp.md#四角点与-pnp) · [IPPE 双解示例](examples/pnp.hpp) · [验证方法](docs/evaluation.md#corners) · [角点测试数据](results/corners.json)

## 视频处理速度

在 Ryzen 7 8845H 上运行 Windows x64 Release 构建，处理完整的 898 帧并保存标注视频和 JSONL，**红蓝双检用时 7.80 秒，只检红方用时 6.42 秒**。处理速度按帧数除以耗时计算。输出视频仍按原片的 30 FPS 播放。

| 输入 | 计时范围 | 红蓝双检 FPS | 只检红方 FPS |
| --- | --- | ---: | ---: |
| 1280 × 720 实拍视频 | 解码、识别、拟合四角、绘图、编码和写盘 | **115.16** | **139.97** |
| 1280 × 720 实拍视频 | 解码、识别、拟合四角和绘图 | 255.35 | 362.74 |
| 1280 × 720 实拍视频 | 检测、分类和四角拟合 | 304.37 | 460.47 |
| 1440 × 1080 模拟 RGGB8 | 转为 BGR、识别和四角拟合 | 165.83 | 290.09 |
| 1440 × 1200 模拟 RGGB8 | 转为 BGR、识别和四角拟合 | 144.02 | 260.97 |

每项均取三轮中位数，包含四角拟合和防抖，不含 PnP 解算。第一行使用 Windows x64、MSVC 19.43 和 OpenCV 4.10.0，其余各行使用 WSL2 Ubuntu 24.04、GCC 13.3 和 OpenCV 4.6.0，均为 Release 构建。模拟 RGGB8 由视频重采样生成，未计相机曝光、传输和 SDK 取帧。**海康相机端到端帧率尚未实测。**

[完整处理耗时](results/video-speed.json) · [分步骤原始记录](results/cpp-speed.json) · [测速命令与环境](docs/evaluation.md#native)

## 分场景准确率与帧率

**720p 合成测试共 2,016 张，正确 2,006 张，准确率 99.50%。** 每种条件包含 288 张，覆盖红蓝两色和六种类别。每张有一块目标板。检测器只输出一个有明确类别的框，且颜色和类别均正确、检测框与真值框的交并比 ≥ 0.5 时，才计为正确。未分类和漏检都计入分母。

| 合成条件 | 正确 / 总数 | 准确率 | 未分类 | 漏检 | 检测、分类与四角拟合 FPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 低亮度 | 288 / 288 | 100.00% | 0 | 0 | 773.46 |
| 局部反光 | 283 / 288 | 98.26% | 3 | 2 | 719.33 |
| 斜视 | 288 / 288 | 100.00% | 0 | 0 | 736.67 |
| 运动模糊 | 288 / 288 | 100.00% | 0 | 0 | 709.44 |
| 小目标（高 24–38 像素） | 288 / 288 | 100.00% | 0 | 0 | 714.57 |
| 灯框局部断裂 | 288 / 288 | 100.00% | 0 | 0 | 729.68 |
| 斜视、运动模糊与曝光变化叠加 | 283 / 288 | 98.26% | 0 | 5 | 756.70 |
| **合计** | **2,006 / 2,016** | **99.50%** | **3** | **7** | **737.06** |

10 张未能正确识别的样本集中在两组。局部反光时有 3 张未分类、2 张漏检，斜视、运动模糊与曝光变化叠加时有 5 张漏检。另测 576 张含空白、线条或干扰数字的负样本，没有一张被赋予明确类别。

**按类别统计**（红蓝合并，每类 336 张）

| 类别 | 1 号 | 3 号 | 4 号 | 7 号（哨兵） | 基地 | 前哨站 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 正确数 | 333 | 334 | 336 | 336 | 331 | 336 |
| 准确率 | 99.11% | 99.40% | 100.00% | 100.00% | 98.51% | 100.00% |

基地有 5 张漏检。手册中的红蓝两色、六类共 12 张标准图均通过四角拟合。实拍样例目前只有红 1 和红 3。合成样本与分类模板取自同一份手册，画面采用单板和纯灰背景。表中 FPS 包含红蓝检测、分类和单帧四角拟合，取三轮中位数。各张样本相互独立，测试时关闭跨帧防抖。准确率仅考核检测框与分类，四角精度单独测试。估算实际处理速度时，请参考上面的[实拍视频测速](#视频处理速度)。

[三轮原始数据](results/stress-720p.json) · [测试方法与复现命令](docs/evaluation.md#stress720) · [C++ 测试程序](tests/stress.cpp)

## 快速开始

本文的四角拟合和测速结果来自 `v0.6.2`。如果下载的程序版本较早，请按[从源码构建](#从源码构建)编译当前代码。

### Windows x64

下载[发布页](https://github.com/ShengwenFu/rm-armor27/releases/latest)中以 `windows-x64.zip` 结尾的压缩包并完整解压。**把一个视频文件拖到 `armor27_cli.exe` 上**，程序会自动开始识别。也可以在解压目录中打开 PowerShell，运行包内样例。

```powershell
.\armor27_cli.exe .\examples\red-3.mp4
```

### Ubuntu

下载以 `ubuntu24.04-x86_64.tar.gz` 结尾的预编译包，在解压目录执行下面的命令。

```bash
sudo apt install libopencv-dev
./armor27_cli examples/red-3.mp4
```

### 输出文件

结果保存在输入视频旁的 `outputs/视频名/` 目录。以 `examples/red-3.mp4` 为例，首次运行会生成以下两个文件。

| 文件 | 内容 |
| --- | --- |
| `examples/outputs/red-3/annotated.mp4` | 带候选框、拟合角点、颜色和类别的无声视频 |
| `examples/outputs/red-3/detections.jsonl` | 每帧一行 JSON，含候选框、四角点、类别、编号和相似度 |

重复运行会创建 `red-3-2/`、`red-3-3/` 等目录。默认模式会打印输出路径、处理进度和候选统计。原视频保持不变。

## 从源码构建

使用 C++17、CMake 3.16 及以上版本和 OpenCV 4。程序使用 CPU 运行，12 个图案模板编入程序。视频后端需能解码输入格式并支持 MP4 编码，仓库原片为 HEVC。

在 Ubuntu 上进入仓库根目录，运行以下命令。

```bash
sudo apt install build-essential cmake libopencv-dev
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target armor27_cli -j
./build/armor27_cli examples/red-3.mp4
```

## 常用选项

默认同时识别红蓝双方。路径带空格时请加引号。

```bash
# 只识别红方，仍然生成两个文件
./build/armor27_cli "my video.mp4" --color red

# 自定义两个输出文件的路径
./build/armor27_cli input.mp4 --preview outputs/marked.mp4 -o outputs/frames.jsonl

# 只保存逐帧记录，跳过绘图和视频编码
./build/armor27_cli input.mp4 -o outputs/frames.jsonl

# 需要自行滤波时，直接导出各帧独立拟合的四点
./build/armor27_cli input.mp4 --raw-corners -o outputs/raw.jsonl

# 将逐帧记录写到标准输出
./build/armor27_cli input.mp4 -o -
```

`--color` 可选 `both`、`red` 或 `blue`。指定 `-o` 或 `--preview` 后按指定路径写入，已有同名输出文件会被替换。只指定 `--preview` 时逐帧记录写到标准输出。标注视频支持 MP4（mp4v）和无损 AVI（FFV1）。输出视频按输入报告的帧率写入，无法读取帧率时使用 30 FPS。

## 如何读结果

视频中的 `RED 3` 表示红方 3 号，`RED ?` 表示找到红方装甲板但图案无法确认。逐帧记录从第 0 帧开始。下面是视频第 0 帧的实际输出。

```json
{
  "frame": 0,
  "plates": [{
    "color": "red", "name": "three", "number": 3, "score": 0.979,
    "box": [[556,464], [623,464], [623,527], [556,527]],
    "points": [[559.752,469.367], [618.963,469.717], [617.886,521.587], [558.429,521.619]],
    "center": [588.758,495.573], "center_norm": [0.459967,0.688295],
    "fit_rms_px": 0.263, "min_inliers": 48
  }]
}
```

| `name` | `number` | 含义 |
| --- | ---: | --- |
| `one` | 1 | 1 号 |
| `three` | 3 | 3 号 |
| `four` | 4 | 4 号 |
| `sentry` | 7 | 哨兵 |
| `base` | `null` | 基地 |
| `outpost` | `null` | 前哨站 |
| `unknown` | `null` | 候选板未能确定类别 |

- `color` 取 `red` 或 `blue`。`plates` 为空表示没有候选板通过筛选。
- `score` 是模板相似度，不代表概率。判定同时考虑最高分和前两类的分差。
- `box` 是原图中旋转外接矩形的四个像素坐标，按顺时针排列。JSONL 中的外接框坐标取整。
- `points` 保留三位小数。只有四点完整时才写出中心与拟合指标。`center` 是四点的算术均值，`center_norm` 将它分别除以图像宽、高。
- `fit_rms_px` 是参与拟合的灯边采样点到直线的均方根距离，`min_inliers` 是四条边中最少的有效采样数，每条边最多 48 个。两者来自防抖前的单帧拟合，不能直接当作角点误差或 PnP 重投影误差。

## 测试与复现

```bash
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/armor27_cli examples/red-3.mp4 --benchmark
```

测试会将原片处理两次，逐帧检查识别结果，重新解码标注视频并检查帧数、分辨率、帧率、首帧标签和原文件完整性。`--benchmark` 只输出测速结果。

[识别流程与实验方法](docs/evaluation.md) · [C++ 接口](docs/cpp.md) · [资料来源](NOTICE.md)

## 致谢

特别感谢 **Jiayi Weng** 在《[Learning Beyond Gradients](https://trinkle23897.github.io/learning-beyond-gradients/)》中提出 **HL（Heuristic Learning，启发式学习）** 的思路。

> Maybe heuristics were not too weak. Maybe they were just too expensive to maintain.
>
> — Jiayi Weng

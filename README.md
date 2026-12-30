# RoboMaster 2027 装甲板视频识别器 · HL

Code 是人工智能最早的形式，而人工智能也终将回归到 code。[Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/)
— Jiayi Weng

![Code 拳击 AlexNet，脚踢 Deep RL](image.png)

**输入一段视频，自动生成标注视频和逐帧识别记录。** 程序逐帧寻找装甲板，标出位置、红蓝颜色和类别，支持 **1、3、4、7 号（哨兵）、基地和前哨站**。无需预先裁图、提供检测框或下载模型。

[下载程序](https://github.com/ShengwenFu/rm-armor27/releases/latest) · [快速开始](#快速开始) · [实拍效果](#实拍效果) · [视频处理速度](#视频处理速度) · [分场景准确率与帧率](#分场景准确率与帧率)

## 实拍效果

[![红方 3 号机器人旋转时的识别效果，白框标出装甲板，问号表示类别未确定](docs/demo.gif)](results/red-3.mp4)

| 红 1 实拍照片 | 第 356 帧 · 两块红 3 | 第 37 帧 · 侧板未分类 |
| :---: | :---: | :---: |
| [![正面红色 1 号](docs/red-1-close.png)](results/red-1.png) | [![两块装甲板都读为红 3](docs/red-3-double.png)](results/red-3.mp4) | [![左侧读为红 3，右侧因图案不清显示问号](docs/red-3-unknown.png)](results/red-3.mp4) |

[实拍原片](examples/red-3.mp4)长 29.93 秒，1280 × 720，30 FPS。**898 帧中每帧都读到了红 3**，其中 431 帧同时读到两块。共检出 1,428 个候选框，1,329 个读为红 3，另有 99 个显示 `?`。这段视频参与过调参，缺少逐块人工标注，无法据此计算实拍准确率或漏检率。

[完整标注视频](results/red-3.mp4) · [逐帧 JSONL](results/red-3.jsonl) · [视频统计](results/video.json) · [红 1 原图](examples/red-1.png)

## 视频处理速度

在 Ryzen 7 8845H 上运行 Windows 发布包，处理完整的 898 帧并保存标注视频和 JSONL，**红蓝双检用时 6.94 秒，只检红方用时 5.88 秒**。处理速度按帧数除以耗时计算。输出视频仍按原片的 30 FPS 播放。

| 输入 | 计时范围 | 红蓝双检 FPS | 只检红方 FPS |
| --- | --- | ---: | ---: |
| 1280 × 720 实拍视频 | 解码、识别、画框、编码和写盘 | **129.45** | **152.77** |
| 1280 × 720 实拍视频 | 解码、识别和画框 | 258.34 | 383.33 |
| 1280 × 720 实拍视频 | 仅检测和分类 | 313.51 | 508.92 |
| 1440 × 1080 模拟 RGGB8 | 转为 BGR、检测和分类 | 201.51 | 391.23 |
| 1440 × 1200 模拟 RGGB8 | 转为 BGR、检测和分类 | 177.23 | 340.21 |

每项均取三轮中位数。第一行使用 Windows x64、MSVC 19.43 和 OpenCV 4.10.0，其余各行使用 WSL2 Ubuntu 24.04、GCC 13.3 和 OpenCV 4.6.0，均为 Release 构建。模拟 RGGB8 由视频重采样生成，未计相机曝光、传输和 SDK 取帧。**海康相机端到端帧率尚未实测。**

[完整处理耗时](results/video-speed.json) · [分步骤原始记录](results/cpp-speed.json) · [测速命令与环境](docs/evaluation.md#native)

## 分场景准确率与帧率

**720p 合成测试共 2,016 张，正确 1,975 张，准确率 97.97%。** 每种条件包含 288 张，覆盖红蓝两色和六种类别。每张只有一块目标板，检测器必须只给出一个明确类别，颜色、类别均正确且检测框与真值框的交并比 ≥ 0.5 才算正确。未分类和漏检都计入分母。

| 合成条件 | 正确 / 总数 | 准确率 | 未分类 | 漏检 | 检测与分类 FPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 低亮度 | 288 / 288 | 100.00% | 0 | 0 | 817.03 |
| 局部反光 | 283 / 288 | 98.26% | 3 | 2 | 751.70 |
| 斜视 | 288 / 288 | 100.00% | 0 | 0 | 755.80 |
| 运动模糊 | 288 / 288 | 100.00% | 0 | 0 | 771.64 |
| 小目标（高 24–38 像素）与 JPEG 压缩 | 270 / 288 | 93.75% | 17 | 1 | 659.27 |
| 灯框局部断裂 | 288 / 288 | 100.00% | 0 | 0 | 749.04 |
| 斜视、模糊、曝光变化与压缩叠加 | 270 / 288 | 93.75% | 4 | 14 | 697.78 |
| **合计** | **1,975 / 2,016** | **97.97%** | **24** | **17** | **738.26** |

小目标压缩后，18 个失败样本中有 17 个仍能找到框。多种干扰叠加时，18 个失败样本中有 14 个漏检。另测 576 张含空白、线条或干扰数字的负样本，没有一张被赋予明确类别。

**按类别统计**（红蓝合并，每类 336 张）

| 类别 | 1 号 | 3 号 | 4 号 | 7 号（哨兵） | 基地 | 前哨站 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 正确数 | 333 | 331 | 334 | 336 | 308 | 333 |
| 准确率 | 99.11% | 98.51% | 99.40% | 100.00% | 91.67% | 99.11% |

基地的准确率最低，有 18 张未分类、10 张漏检。实拍样例目前只有红 1 和红 3。合成样本与分类模板取自同一份手册，画面采用单板和纯灰背景。表中 FPS 仅计红蓝检测与分类，取三轮中位数。估算实际处理速度时，请参考上面的[实拍视频测速](#视频处理速度)。

[三轮原始数据](results/stress-720p.json) · [测试方法与复现命令](docs/evaluation.md#stress720) · [C++ 测试程序](tests/stress.cpp)

## 快速开始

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
| `examples/outputs/red-3/annotated.mp4` | 带装甲板框、颜色和类别的无声视频 |
| `examples/outputs/red-3/detections.jsonl` | 每帧一行 JSON，含位置、类别、编号和相似度 |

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

# 将逐帧记录写到标准输出
./build/armor27_cli input.mp4 -o -
```

`--color` 可选 `both`、`red` 或 `blue`。指定 `-o` 或 `--preview` 后按指定路径写入，已有同名输出文件会被替换。只指定 `--preview` 时逐帧记录写到标准输出。标注视频支持 MP4（mp4v）和无损 AVI（FFV1）。输出视频按输入报告的帧率写入，无法读取帧率时使用 30 FPS。

## 如何读结果

视频中的 `RED 3` 表示红方 3 号，`RED ?` 表示找到红方装甲板但图案无法确认。逐帧记录从第 0 帧开始。下面是视频第 0 帧的实际输出。

```json
{"frame": 0, "plates": [{"color": "red", "name": "three", "number": 3, "score": 0.979, "box": [[556, 464], [623, 464], [623, 527], [556, 527]]}]}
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
- `box` 是原图中旋转外接矩形的四个像素坐标，按顺时针排列。透视校正只用于分类，输出框不适合作为精确标定角点。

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

# RoboMaster 2027 装甲板视频识别器 · HL

Code 是人工智能最早的形式，而人工智能也终将回归到 code。[Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/)
— Jiayi Weng

![Code 拳击 AlexNet，脚踢 Deep RL](image.png)

**输入一段视频，自动生成标注视频和逐帧识别记录。** 程序逐帧寻找装甲板，标出位置、红蓝颜色和类别，支持 **1、3、4、7 号（哨兵）、基地和前哨站**。无需预先裁图、提供检测框或下载模型。

[![红方 3 号机器人旋转时的识别效果，白框标出装甲板，问号表示类别未确定](docs/demo.gif)](results/red-3.mp4)

[下载程序](https://github.com/ShengwenFu/rm-armor27/releases/latest) · [原始实拍视频](examples/red-3.mp4) · [完整标注视频](results/red-3.mp4) · [逐帧 JSONL](results/red-3.jsonl)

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

## 实测结果

用 Windows x64 发布包处理仓库里的 29.93 秒原片，**从启动到写完两个结果文件用时 7.46 秒**，约 **120.35 帧/秒**。输入和输出视频都是 1280 × 720、30 FPS，共 898 帧。

测试环境为 Ryzen 7 8845H、MSVC 19.43 Release、OpenCV 4.10.0。先完整试跑一次，再取三轮耗时中位数。计时包括解码、检测、分类、绘图、视频编码和写盘。[三轮记录](results/video-speed.json) · [分步骤测速](docs/evaluation.md#native)

[逐帧统计](results/video.json)显示，原片 898 帧中每帧至少读到一块红 3，其中 431 帧同时读到两块。1,428 个候选框中有 1,329 个读为红 3，99 个未确定类别。视频参与过调参，缺少逐块标注，不能据此推算赛场准确率。实拍样例覆盖[红 1 照片](results/red-1.png)和红 3 视频，其他类别用手册图案及其合成样本验证。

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

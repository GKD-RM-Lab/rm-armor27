# 实验与复现

[返回首页](../README.md) · [视频数据](../results/video.json) · [完整视频处理耗时](../results/video-speed.json) · [分步骤测速](../results/cpp-speed.json) · [合成测试明细](../results/stress.json)

## 从视频到识别结果

`armor27_cli` 直接读取视频，按解码顺序处理每一帧。默认在输入视频旁生成 `outputs/视频名/annotated.mp4` 和 `outputs/视频名/detections.jsonl`。每一行记录对应标注视频中的同一帧，未识别到候选板时也会写入空数组。各帧独立识别，不使用跨帧追踪。

## 单帧识别流程

1. **寻找灯框**。分别计算红蓝通道差，根据直方图的亮端调整阈值。候选灯框至少三边需要有主色证据，以减少黄色灯光、青色灯光和白色反光带来的干扰。
2. **校正斜视**。把候选区域变换到 64 × 64，在四边寻找灯珠亮度峰值，排除离群点后拟合边线。至少三条边可靠时，同时保留粗裁剪和校正图。只有一对相对亮边可靠时，保留粗裁剪并提高分类门槛。
3. **匹配图案**。取中央 46 × 46 区域，截断极端亮度后平滑，尝试五个横向偏移。整体图案相似度占 58%，去除逐列均值后的笔画相似度占 42%。对同一类别的红蓝模板取最高分，颜色由灯框单独确定。
4. **决定是否输出类别**。最高分类得分需超过 0.72，宽高比小于 0.55 时门槛提高 0.04，边线或对比度不足时再提高 0.03。前两类分差还需超过 0.075。图案不清晰时输出 `unknown`，边框和图案证据都弱时丢弃候选。

## 实拍视频和照片

[红 3 原片](../examples/red-3.mp4) 时长约 29.93 秒，共 898 帧，分辨率 1280 × 720，录制帧率 30 FPS。[识别视频](../results/red-3.mp4) 保留完整画面和帧序。按帧查阅 [JSONL](../results/red-3.jsonl) 即可核对每块板的位置、读数和得分。第 356 帧对应文件第 357 行，画面中两块板均识别为红 3，得分分别为 0.93 和 0.86。

[红 1 输入照片](../examples/red-1.png) 以解码后的 PNG 保存，配有[标注图](../results/red-1.png)和[单帧输出](../results/red-1.jsonl)。

```bash
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/armor27_cli examples/red-3.mp4 -o outputs/replay.jsonl
./build/tests/armor27_check results/red-3.jsonl outputs/replay.jsonl
```

[核对程序](../tests/check_replay.cpp)逐帧检查帧号、候选数量、颜色、类别、编号、相似度和四个角点，并输出与 [video.json](../results/video.json) 同格式的统计数据。考虑不同解码器、平台和 OpenCV 的舍入差异，坐标容差为 1 像素，相似度容差为 0.001。仓库中的标注图、视频和逐帧记录均由 `armor27_cli` 生成，视频从无损 AVI 转为 H.264 以便浏览器播放。

共输出 1,428 个候选框，其中 1,329 个读为红 3，99 个为 `unknown`。同一帧可同时包含已识别和未分类的板。视频参与过调参，缺少独立真值标注。极端侧视、强遮挡、严重压缩和同色灯框粘连仍可能导致漏检或误判。

## 处理完整视频需要多久

Windows x64 发布包每次生成标注视频和 JSONL。解压后在程序所在目录运行以下命令，两种模式各预热一次，再交替测量三轮。

```powershell
.\armor27_cli.exe examples/red-3.mp4
.\armor27_cli.exe examples/red-3.mp4 --color red
1..3 | ForEach-Object {
    (Measure-Command { .\armor27_cli.exe examples/red-3.mp4 }).TotalSeconds
    (Measure-Command { .\armor27_cli.exe examples/red-3.mp4 --color red }).TotalSeconds
}
```

[原始计时](../results/video-speed.json)使用 Ryzen 7 8845H、MSVC 19.43 Release 和 OpenCV 4.10.0，覆盖程序启动、解码、检测、分类、绘图、编码和写盘，直到进程退出。每轮结束后另外运行 `armor27_check`，两种模式的 898 帧输出都与仓库记录一致。每轮用 898 除以未取整的秒数得到 FPS，表中展示三轮中位数。

| 搜索颜色 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 中位 FPS |
| --- | ---: | ---: | ---: | ---: |
| 红蓝 | 6.937 s | 6.938 s | 6.905 s | 129.45 |
| 红 | 5.829 s | 5.878 s | 5.936 s | 152.77 |

<a id="classifier"></a>

## 已知四角点时的分类耗时

[分类回放程序](../tests/classifier_replay.cpp)读取同一段红 3 视频，在每帧检测完成后，将每块板未经取整的四个角点传给 `Classifier::classify`。自动判断红蓝并核对颜色、类别、原始角点及相似度。898 帧中 1,428 个候选框全部一致，包含 99 个 `unknown`。两条路径共用同一套分类逻辑，这项测试验证接口一致性，无法衡量独立数据上的准确率。

```bash
./build/tests/armor27_classifier_replay examples/red-3.mp4
```

每轮从第一帧开始，只计单次分类调用，不另做预热。输入图像刚由检测器处理过，可能受缓存影响。解码、找框、构造分类器和绘图均在计时区间外。使用下文相同的 Release 环境，三轮平均耗时的中位数为 **0.285 ms/块**，P95 的中位数为 **0.380 ms/块**。[原始记录](../results/cpp-speed.json)中 `classifier.runs` 对应这一测试。每帧的候选数量不固定，单块耗时不能直接换算成相机帧率。

<a id="native"></a>

## 整帧检测与分类测速

按[从源码构建](../README.md#从源码构建)编译 Release 程序后，在仓库根目录运行以下命令。

```bash
./build/armor27_cli examples/red-3.mp4 --benchmark
./build/armor27_cli examples/red-3.mp4 --benchmark --color red
./build/armor27_cli examples/red-3.mp4 --benchmark --bayer 1440 1080
./build/armor27_cli examples/red-3.mp4 --benchmark --bayer 1440 1080 --color red
./build/armor27_cli examples/red-3.mp4 --benchmark --bayer 1440 1200
./build/armor27_cli examples/red-3.mp4 --benchmark --bayer 1440 1200 --color red
```

[各轮原始记录](../results/cpp-speed.json)来自 Ryzen 7 8845H、WSL2 Ubuntu 24.04、GCC 13.3、OpenCV 4.6.0。OpenCV 报告的线程数为 16。整帧测速每轮预热 8 帧，再重开视频处理全部 898 帧。每个模式跑 3 轮，下表的每列分别取 3 轮中位数。P95 表示约 95% 的帧在这一时间内完成。

| 输入 | 搜索颜色 | 计时范围 | 平均耗时 | P95 | 吞吐量 |
| --- | --- | --- | ---: | ---: | ---: |
| 1280 × 720 原片 | 红蓝 | 检测和分类 | 3.19 ms | 4.23 ms | 313.51 FPS |
| 1280 × 720 原片 | 红 | 检测和分类 | 1.96 ms | 2.74 ms | 508.92 FPS |
| 1440 × 1080 模拟 RGGB8 | 红蓝 | 转色和识别 | 4.96 ms | 6.13 ms | 201.51 FPS |
| 1440 × 1080 模拟 RGGB8 | 红 | 转色和识别 | 2.56 ms | 3.32 ms | 391.23 FPS |
| 1440 × 1200 模拟 RGGB8 | 红蓝 | 转色和识别 | 5.64 ms | 7.01 ms | 177.23 FPS |
| 1440 × 1200 模拟 RGGB8 | 红 | 转色和识别 | 2.94 ms | 3.80 ms | 340.21 FPS |

720p 的检测和分类只计 `detector.detect` 调用。加入解码和绘图后，红蓝双检为 258.34 FPS，只检红方为 383.33 FPS，均不含显示、编码和写盘。模拟输入先居中裁剪、缩放并采样 RGGB8，再计时 OpenCV 转 BGR 和识别，排除制作模拟输入、USB 传输、相机 SDK、绘图及后续处理。重采样可能产生伪色，改变候选框数量。所有数据均为离线回放，不代表海康相机实机帧率。

C++ 通过一张有符号的红蓝差值直方图为两种颜色计算阈值，按图像行并行统计，复用掩膜和形态学处理缓冲区。模板的笔画特征在构造检测器时计算一次。各帧独立处理，保留原图分辨率和分类门槛。

## 手册与模板

常规构建直接读取 [assets/templates.f32](../assets/templates.f32)，运行时不需要额外文件。模板按红方、蓝方排列，每种颜色依次为 `one`、`three`、`four`、`sentry`、`base`、`outpost`。每个模板包含 46 × 46 个按行存放的小端 IEEE 754 单精度浮点数，文件共 101,568 字节。

如需重建模板或生成合成测试集，请准备《RoboMaster 2027 机甲大师高校系列赛机器人制作规范手册》V1.1.0（2026 年 12 月 30 日）。仓库不含手册。示例使用 MuPDF 的 `mutool` 将 PDF 第 95–100 页按 72 dpi 导出为 596 × 842 的 PNG，文件名为 `95.png` 到 `100.png`。

```bash
mkdir -p outputs/pages
mutool draw -r 72 -o outputs/pages/%d.png manual.pdf 95-100
./build/armor27_templates outputs/pages outputs/rebuilt.f32
./build/tests/armor27_stress outputs/pages
```

[模板提取工具](../src/build_templates.cpp)使用这一版手册的固定坐标，只写入新文件，不会替换仓库模板。不同 PDF 渲染器可能改变灯珠边缘与拟合结果，重建后需重新验证。`armor27_stress` 使用编译进库的模板，先用整页检测和单板裁图两种方式核对六页中红蓝共 12 个图案的类别，再进行合成测试。如需验证重建的模板，请在另一个构建目录配置 `-DARMOR27_TEMPLATE_FILE="$PWD/outputs/rebuilt.f32"` 后重新编译，避免影响默认构建。

## 144 × 144 合成样本测试

[测试程序](../tests/stress.cpp)使用手工确定的区域生成样本。随机种子固定为 2027，每种条件下 12 种颜色与图案组合各生成 24 张。小目标组将板高设为 24–38 像素，其他组为 46–83 像素。混合组叠加斜视、运动模糊和曝光变化。所有组都直接使用生成的 BGR 像素进行检测。每张正样本有一个已知目标。只有输出一个明确类别、颜色及类别都正确，且检测框与目标交并比（IoU）至少为 0.5 时才计为正确。

| 条件 | 正确 | 未分类 | 漏检 | 错误 |
| --- | ---: | ---: | ---: | ---: |
| 低亮度 | 288 | 0 | 0 | 0 |
| 局部反光 | 284 | 3 | 1 | 0 |
| 斜视 | 288 | 0 | 0 | 0 |
| 运动模糊 | 288 | 0 | 0 | 0 |
| 小目标（高 24–38 像素） | 288 | 0 | 0 | 0 |
| 灯框局部断裂 | 288 | 0 | 0 | 0 |
| 斜视、运动模糊与曝光变化叠加 | 283 | 0 | 5 | 0 |
| **合计** | **2,007** | **3** | **6** | **0** |

本次使用 MuPDF 1.23.10 和 OpenCV 4.6.0。2,016 张正样本中有 99.55% 满足上述条件。另有 576 张负样本保留灯框，内部替换为空白、竖条、圆、十字或数字 2、5、8、9。出现任一明确分类即计为误报，本次为 0 张。**模板和合成样本来自同一份手册**，结果仅反映这些退化和干扰条件下的表现。

<a id="stress720"></a>

## 720p 分场景准确率与帧率

[首页的分场景表](../README.md#分场景准确率与帧率)来自[三轮原始记录](../results/stress-720p.json)。按上文步骤准备手册页并构建测试程序，在仓库根目录执行以下命令。

```bash
for run in 1 2 3; do
  ./build/tests/armor27_stress outputs/pages --benchmark-720p > "outputs/stress-720p-$run.json"
done
```

`--benchmark-720p` 将每张 144 × 144 样本原样放在 1280 × 720 画面中央，外围为 BGR 各通道值均为 24 的灰色背景。程序同步平移真值坐标，再在整帧上搜索红蓝装甲板。画面尺寸会影响检测结果，两个尺寸的统计各自独立。720p 测试每轮 2,016 张正样本中有 2,006 张正确、3 张未分类、7 张漏检，准确率为 99.50%。三个轮次用相同的随机种子，准确率只计一轮的样本量。按类别统计时合并两种颜色和七种条件，每类共 336 张。

测速环境与上面的 WSL2 整帧测速相同。每轮用第一张正样本预热 8 次，随后只累计 `Detector::detect` 的耗时，排除样本生成、贴图、判分和负样本。单项 FPS 为 288 除以该组耗时，总 FPS 为 2,016 除以七组耗时之和，分别取三轮中位数。单板和纯色背景减少了需要检查的轮廓数量，实拍场景请参考[视频处理速度](../README.md#视频处理速度)。

# 让双 V100 留给语言模型，图片交给 CPU

服务重启后，一段带多张图片的长对话要等很久才能继续。日志里有两段等待。先是独立进程 `strata-vision` 用 CPU 把历史图片重新转成特征，随后两张 V100 才读取文本和视觉特征。加快第二步帮不到第一步。

两张 V100 当时各只剩约 711 和 337 MiB 显存。我们保留 Q5 的专家分配、图片分辨率和每张图最多 1,024 个视觉 token 的设置，只改 CPU 视觉编码。线上最终选用 [C++ 补丁](vision.patch) 和 12 个线程。

## 加速了多少？

在 Linux 虚拟机的 16 个 vCPU 上测试，宿主机为 10 核 20 线程，支持 AVX2、FMA、F16C，每核 L2 为 256 KiB。每个版本独立编码同一批 11 张合成图片，共 7,849 个视觉 token。

| 版本 | 整批编码 | 耗时降低 | 吞吐提升 |
|---|---:|---:|---:|
| 原版，8 线程 | 89.963 秒 | — | — |
| 优化版，8 线程 | 67.486 秒 | 25.0% | 33.3% |
| 优化版，12 线程 | 57.274 秒 | 36.3% | 57.1% |

**只看代码变化，应该比较前两行。** 末行还增加了线程数。11 张图按优化 8、优化 12、原版 8 的顺序各测一轮，单独提交每张图片，计时从发送 ENC 到接收 OK。未计模型加载、主模型预填充和生成，未走服务的图片缓存。

另一组在 8 线程下按原版、优化版、优化版、原版、原版、优化版交替测试。下表取每版三轮中位数。

| 合成图 | 视觉 token | 原版 | 优化版 |
|---|---:|---:|---:|
| 小图 | 100 | 0.602 秒 | 0.614 秒 |
| 几何图 | 300 | 2.211 秒 | 1.989 秒 |
| 票据 | 330 | 2.570 秒 | 2.291 秒 |
| 图表 | 330 | 2.529 秒 | 2.224 秒 |
| 大图 | 1,024 | 13.775 秒 | 9.308 秒 |

小图略慢，大图耗时降低约 32%。另测了一张 986-token 随机图。两组共 17 种合成输入，每种输入在不同版本生成的完整 SVE 特征文件 SHA-256 一致。这一结论只覆盖已测样本。[逐次耗时与哈希](measurements.csv) · [分阶段计时，单位 ms](stages.csv)

## 改了哪两处？

1. **把大矩阵分成较小的行块。** 原实现可能让每个输出列块反复遍历很长的输入。在 AVX2 路径把每块控制到最多 144 行。256 列的 FP32 输入子块约 144 KiB，能给同一个 L2 中的权重和输出留出空间。点积累加顺序不变。
2. **给转置后的 K 矩阵每行留 64 字节空隙。** 1,024 个视觉 token 在编码器内部对应 4,096 个 patch。原行距为 16,384 字节，新行距为 16,448 字节，目的是分散对相同缓存组的访问。填充不参与注意力计算。

大图注意力阶段中位数从 4.813 秒降到 3.359 秒，前馈网络降维从 2.922 秒降到 1.783 秒。这里测的是两处改动的组合效果，没有用硬件计数器单独验证缓存未命中率。

## 如何复现

从本仓库根目录执行。只复算公开数据需要 Python 3.9+，无需下载权重。

```sh
python3 vision/analyze.py
python3 vision/roofline.py
```

**视觉编码器与文本引擎使用不同提交。** 视觉补丁基于 [Strata 18d4670](https://github.com/Niko1221/Strata/tree/18d4670a1a0bd08a683dfff98c446feaa86dc739)，上游代码适用[原 MIT 声明](../patches/LICENSE-Strata)。不要把这个补丁直接套到文本引擎的 QSA 分支。

以下脚本需要 Git、CMake 和 C++ 编译器。它从本地 Git 存档提取指定版本，写入新目录，保持原工作树不变。建议在目标 CPU 上构建。若要严格对比，原版也请用同一提交、相同编译选项构建。

```sh
git clone https://github.com/Niko1221/Strata.git local/Strata
bash vision/build.sh local/Strata local/vision-avx2
```

准备好原版编码器、Q5 文本模型的 trunk40.gguf 和匹配的 mmproj-BF16.gguf，分别把绝对路径放入 STOCK、MODEL、MMPROJ。以下命令用 [synthetic.py](synthetic.py) 生成 11 张随机图，不需要用户图片。输出 CSV 必须是新文件。

```sh
python3 vision/benchmark.py --stock "$STOCK" \
  --optimized local/vision-avx2/build/bin/strata-vision \
  --model "$MODEL" --mmproj "$MMPROJ" --output local/my-vision.csv
python3 vision/analyze.py local/my-vision.csv
```

复跑数据需要在自己的机器上对比，不要求跨机器哈希相同。另 6 张配对测试图只提供历史数据。未验证其他 CPU 架构的收益。

## 如何接入

在 [Q5 分层模板](../configs/q5-split.json) 的副本中，**只改现有 vision 对象的 exe 和 threads**，保留模型路径、`gpu: false` 和 `max_tokens: 1024`。下面是完整对象示例，路径按实际目录替换。

```json
{
  "vision": {
    "exe": "/opt/qwen4/vision-avx2/build/bin/strata-vision",
    "mmproj": "/opt/qwen4/shared/weights/mmproj-BF16.gguf",
    "model": "/opt/qwen4/q5/trunk40.gguf",
    "gpu": false,
    "max_tokens": 1024,
    "threads": 12
  }
}
```

先备份配置，等队列空闲再重启。重启会清空进程内会话缓存。确认日志显示 CPU 和 12 线程，再用一张未缓存的票据验收。回滚时换回原来的 exe 和 8 线程。这里只优化图片编码，文本模型的思考预算、分层和上下文不变。

## 哪些方案没有采用？

- [Rust 核心](experiments/kernels.rs) 通过 C ABI 处理 AVX2 矩阵乘法并额外打包输入。8 线程大图单次 9.591 秒，未超过优化版 C++ 的中位数。可在运行 build.sh 后执行 `bash vision/experiments/rustbuild.sh local/vision-avx2`，需 x86-64、Rust、GNU C++、patch 和 Unix Makefiles。
- [注意力分块实验](experiments/panels.patch) 和 [Rust 桥接补丁](experiments/rust.patch) 都以已经应用 vision.patch 的源码为起点，属于不同实验。注意力分块只在部分样本上略快。
- [PyTorch CPU 微基准](experiments/torch_test.py) 用合成张量估算 27 层矩阵积，未覆盖完整编码，不纳入端到端排名。12 线程下 4,096 个 patch 的矩阵部分估计为 10.42 秒。
- 曾尝试达到原版 6 倍吞吐。按现有直接稠密算法，11 张图的主要矩阵积约 38.85 TFLOP。乐观假设 10 个物理核都能持续 4.6 GHz、每核每周期两条 256 位 FP32 FMA，光矩阵积约需 26.4 秒，已超过目标 15 秒。这是对该算法的估算，不是所有算法的下界。

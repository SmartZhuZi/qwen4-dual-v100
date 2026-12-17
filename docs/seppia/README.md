# Seppia 对双 V100 的价值

2026-12-17。先保留 Strata，在同一套 SC117 Q5_K_XL 上独立实现与验证可迁移的优化思路。本轮只读检查了 Seppia [跑分版本 d1d7b4f](https://github.com/sfumato-ai/seppia/tree/d1d7b4f702b23752fb9f73cc5d170c9e98f088a5)、[审查时的主线 bd066a2](https://github.com/sfumato-ai/seppia/tree/bd066a24c4afd08b4430e8301f31c7423d871f11) 和第三方原始日志。没有在 V100 编译、运行 Seppia 或改线上配置。

## 先弄清 691 的含义

[原始计时脚本](https://github.com/sayomiyori/qwen4-35b-a3b-lab/blob/main/bench/short_code.py) 使用俄文 LRU、TTL、命中统计与单元测试提示，temperature 0，关闭思考，输出上限 600，客户端取生成 token 数除以首 token 后的时间。[汇总文档](https://github.com/sayomiyori/qwen4-35b-a3b-lab/blob/main/docs/single-rtx-3090-benchmarks.md) 对短任务上限的描述与脚本有出入，原始日志每次均返回 600。

|项目|结果与边界|
|---|---|
|[INT8 参数组](https://github.com/sayomiyori/qwen4-35b-a3b-lab/blob/main/benchmarks/raw/logs/seppia_main1212_int8_262k_results.txt)|原版 UD-IQ4_XS，262K 容量。三次预热后分别 692.1、690.9、690.6，平均 691.2 tok/s。B 树输入 184、输出 10953，531.2 tok/s，编译失败。541.2 属于 v0.6.3。|
|[Seal2 组](https://github.com/sayomiyori/qwen4-35b-a3b-lab/blob/main/benchmarks/raw/logs/seppia_main1212_seal2_512k_results.txt)|同版本 512K 容量，短代码 680.0，B 树 481.7，编译通过。两组输出不同，不能将编译成败归因于 KV 格式。|
|[同一第三方评测中的其他负载](https://github.com/sayomiyori/qwen4-35b-a3b-lab/blob/main/docs/single-rtx-3090-benchmarks.md)|自由写作贪心 297.2 tok/s。974063 token 的 Seal2 结果为 136 tok/s、22.8 GiB、2/2 检索命中，只能证明特定检索场景。|
|[Seppia 自测数据](https://github.com/sfumato-ai/seppia/blob/d1d7b4f702b23752fb9f73cc5d170c9e98f088a5/benchmark/metrics.json)|记录的是另一提交 5ff8570。相同 3090、UD-IQ4_XS、8 位 KV 的综合短任务，关闭草稿 156.8，原生 MTP 301.6，DFlash2 359.2 tok/s。DFlash2 对无草稿约 2.29 倍。代码子集 571.1。无法分离出特定内核对 691 的贡献。|

本地[上轮数据](../../decode/df250/summary.csv)为双 V100 每卡 250 W、SC117 Q5_K_XL、1M 容量、原有 56 条零输入复用、含 44 条 low 思考题。Python 长输出 1536 token，P 为 281.11 tok/s，D 为 285.71。高思考三题另计。双方硬件、输入语言、思考、权重、输出长度和计时边界均有差异。

## 三条有价值的路径

1. **长文预填充。** [forward.cpp](https://github.com/sfumato-ai/seppia/blob/d1d7b4f702b23752fb9f73cc5d170c9e98f088a5/src/models/qwen4/forward.cpp#L765-L850) 复用量化激活并支持合并投影，输入相同时可以减少重复量化、启动及中间写回。[QSA 选择器](https://github.com/sfumato-ai/seppia/blob/d1d7b4f702b23752fb9f73cc5d170c9e98f088a5/src/kernels/attn/qsa_indexer.cu#L1740-L1824) 分块打分，再走融合 top-k。先在 15K、83K、243K 用 Nsight 查 Strata 已覆盖哪些步骤，找实际重复工作，复用现有 SM70 点积与舍入。先逐位比对激活及 top-k ID，尤其检查同分、尾块和多段追加，避免再引入历史 QSA 行块问题。
2. **短文 Decode。** [草稿词表分档](https://github.com/sfumato-ai/seppia/blob/d1d7b4f702b23752fb9f73cc5d170c9e98f088a5/src/models/common/dflash2.h#L40-L43) 及[动态切换](https://github.com/sfumato-ai/seppia/blob/d1d7b4f702b23752fb9f73cc5d170c9e98f088a5/src/models/common/dflash2.cpp#L1480-L1564) 值得单测。适用时，跑分版可在 65536、98304、151552 与全表间切换，每个缩减档保留 512 个近期热词槽。保留主模型全词表，先对本机 106299 词草稿头做中文、代码及推理分组覆盖分析。[成本调度](https://github.com/sfumato-ai/seppia/blob/d1d7b4f702b23752fb9f73cc5d170c9e98f088a5/src/models/common/dflash2_kernels.cu#L2494-L2506) 与我们已有的按期望产出选窗口思路相近。[验证器](https://github.com/sfumato-ai/seppia/blob/d1d7b4f702b23752fb9f73cc5d170c9e98f088a5/src/models/qwen4/spec.cpp#L458-L480) 对树形验证有额外条件，含 embedding 不放主机，Seal2 也会排除树形路径。没有证据说明 691 来自树形解码。
3. **百万上下文。** 主线有[专家跨卡拷贝](https://github.com/sfumato-ai/seppia/blob/bd066a24c4afd08b4430e8301f31c7423d871f11/src/models/common/expert_tier.cpp#L629-L653)，同时[多模型服务路由](https://github.com/sfumato-ai/seppia/blob/bd066a24c4afd08b4430e8301f31c7423d871f11/src/serve/router.cpp#L108-L111)明确拒绝多卡张量并行。不能假定它能复用现有 21/19 分层、门控与双头并行。先测保留 INT8 的 QSA 取块去重、合并传输与异步预取。SealKV 作为独立有损实验，不能默认通过无损验收。

## SealKV 容量估算

跑分提交的 [Qwen4 格式解析](https://github.com/sfumato-ai/seppia/blob/d1d7b4f702b23752fb9f73cc5d170c9e98f088a5/src/models/qwen4/arch.h#L79-L104) 会将 int8 请求映射到 FP8。[读取内核](https://github.com/sfumato-ai/seppia/blob/d1d7b4f702b23752fb9f73cc5d170c9e98f088a5/src/kernels/attn/gqa_decode.cu#L79-L86) 解包 E4M3。按[缓存结构](https://github.com/sfumato-ai/seppia/blob/d1d7b4f702b23752fb9f73cc5d170c9e98f088a5/include/seppia/kv.h#L65-L158)与[加载器](https://github.com/sfumato-ai/seppia/blob/d1d7b4f702b23752fb9f73cc5d170c9e98f088a5/src/models/qwen4/load.cpp#L1915-L1925)的默认几何计算，10 个完整注意力层各 2 个 KV 头，维度 256。30 个 GDN 层不产生逐 token 增长的这份缓存。Seal2 每 16 token 每头 K/V 和辅助数据占 2464 字节，折合每值 2.40625 位。

|1,048,576 token|K/V 与块元数据 GiB|含索引、固定区和窗口备份 GiB|
|---|---:|---:|
|8 位 FP8|10.000|10.313|
|Seal4|5.508|5.833|
|Seal3 或 Seal42|4.258|4.583|
|Seal2|3.008|3.333|

[容量表](kv.csv)由 [estimate.py](estimate.py) 生成。只估算这些缓存项，未计权重、其他状态、临时工作区、驱动、对齐和按需分配。当前 Strata 在主机保留大量 KV，每个 QSA 层只常驻 20480 个位置。[此前 242746 token 实测](streaming.csv) 显存块命中 87.29%，从 RAM 读入 1200.3 MiB。即使总容量压缩，实际 PCIe 拷贝和解码耗时也需单独测。尤其当一次只需 4 个 token 却整块搬运 16 个 token 时，单头 2464 字节反而高于原始 8 位 4-token K/V 的 2048 字节。这只是粗粒度搬运的假设案例。建议记录每个 16-token 块中被选中的子块数。

## V100 约束及实验门槛

[主线构建](https://github.com/sfumato-ai/seppia/blob/bd066a24c4afd08b4430e8301f31c7423d871f11/CMakeLists.txt#L22-L24) 默认 86、89、120。[通用矩阵指令](https://github.com/sfumato-ai/seppia/blob/d1d7b4f702b23752fb9f73cc5d170c9e98f088a5/src/kernels/common/mma.cuh#L14-L35) 用 m16n8k16 BF16 和 FP16，按 [NVIDIA PTX 规范](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma) 均需要 SM80 以上。[V100 为 SM70](https://developer.nvidia.com/cuda/gpus/legacy)。需要重写相应计算与数据装载，单改架构参数不足。Seppia 采用 [BSL 1.1](https://github.com/sfumato-ai/seppia/blob/bd066a24c4afd08b4430e8301f31c7423d871f11/LICENSE)，公开项目独立实现算法，避免将受原许可约束的源码按 MIT 发布。

以本地 P 的 14.179 ms/轮和 3.678 token/轮计算，40% 目标为 312.89 tok/s。每轮产出不变时，需降到 11.755 ms/轮。即便假设草稿阶段 1.207 ms 整段免费且接受率不变，仍约 283.53 tok/s。应优先查主模型验证路径和连续命中长度。

第一步用独立合成样本对齐 600 token LRU 探针，单列关思考速度，不替代 56+3 验收。对草稿短表做影子统计，无需切换服务或改主模型。第二步只试命中率高且能省时的档位，比较固定词表、动态词表和原版，检查草稿耗时、验证轮数、目标输出、推理哈希和任务得分。压缩 KV 另做 BF16/INT8 基准、长文多跳、近似干扰、工具参数、长思考与回滚一致性测试。

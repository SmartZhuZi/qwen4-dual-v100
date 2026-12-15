# 复现指南

## 平台和准备

- Linux 虚拟机，双 Tesla V100-SXM2 16 GiB，PCIe 3.0 ×8/卡，NV6，驱动 570.211.01，CUDA 12.9 工具链。早期配置 72,000 MiB 来宾内存，后期 96,000 MiB。实验从 2026-12-09 至 12-15。
- 引擎使用 [Strata-V100 的指定提交](https://github.com/akmarwah03/Strata-V100/tree/eeb6216f7a271c75fca2bc40a887e3f439cc6a27) 加[本地修正](../patches/README.md)。不同提交的参数和 Volta 默认开关可能变化。
- Q5、Q8 来自 [SC117 GGUF 固定版本](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/tree/57285de72954480f6d2a9016670fc8376ce8c4ab)，分别使用 UD-Q5_K_XL 与 UD-Q8_K_XL。早期 SC117 Q4_K_M 复用了原版 Q4 的 PLE 分片和 tokenizer。权重来源和 PLE 策略有差别，本次并非严格的单变量精度实验。
- 先按模型仓库 LFS SHA-256 验证分片。需要已准备好的专家路由 profile、DFlash2 Q4_0 selq4 pack、draft vocab、tokenizer 和匹配的视觉组件。模板不包含这些资产。若只检查统计，请直接运行 `python3 tools/report.py`。

以下是这次 Q5 的文件布局示例。将模板中的 `/opt/qwen4` 替换为自己的目录。先在临时目录准备模型，避免覆盖已有服务。

```sh
# SRC 指向已应用补丁的上游代码，Q5 指向单独的 Q5 目录
python3 "$SRC/terminal/tools/qwen4_split_gguf.py" \
  --gguf "$Q5/weights/Qwen4-35B-A3B-abliterated-UD-Q5_K_XL-00001-of-00002.gguf" \
  --out "$Q5/trunk40.gguf"
python3 "$SRC/terminal/tools/iq_pack.py" --gguf "$Q5/trunk40.gguf" \
  --out "$Q5/pack-trunk40" --compat-bf16
```

检查配置中的 `exe`、`cwd`、`--pack`、`--ple-gguf`、`--expert-profile`、`--draft-model`、`--mtp-draft-vocab`、`vision` 和日志目录。使用上游 Python 环境，从其 terminal 目录启动，路径变量使用绝对路径。鉴权由自己的服务环境提供。

```sh
cd "$SRC/terminal"
python3 -m serve.server --engine strata --config "$CONFIG" \
  --host 127.0.0.1 --port 8088 --parallel 1 --offline
```

### 两份配置如何选

| | [专家分配版](../configs/q5-peer.json) | [分层版](../configs/q5-split.json) |
|---|---:|---:|
| 窗口 | 1,048,576 | 1,048,576 |
| 预填充分块 | 2,048 | 4,096 |
| 分卡方式 | peer-device 1 | layer_split 21 |
| 专家分布 | 4,070 + 6,170 | 5,376 + 4,864 |
| 显存预留参数 | 640 MiB | 384 MiB |
| 最长实测输入 | 1,017,660 | 498,534 |

两套配置都使用 INT8 KV、每层 20,480 个 GPU 驻留位置、DFlash2 spec 6、置信度 0.35。1M 配置的 K/V 后备池约 10.31 GiB，Q5 PLE 锁页约 14.3 GiB。后期实验的临时服务设置了 78 GiB 内存上限和 28 GiB 锁页上限。检查日志里的 `locked in RAM`、专家数量、DFlash2 启动和健康接口的 `max_context`。分层版在 GPU1 上采样到约 357 MiB 空闲显存，余量很小。功耗限制由显卡驱动独立控制，JSON 不会设置它。

## 测量方法

将 API_BASE 设为自己可信的 OpenAI 兼容服务地址，包含 /v1。若需要鉴权，通过环境变量 QWEN_API_KEY 传入。示例客户端不读取本机文件作为模型输入，不跟随重定向，不打印凭据或模型原文。

```sh
# 从本仓库根目录运行。去掉 --run 则只构造请求。
python3 tools/probe.py reasoning_ledger --run --base-url "$API_BASE"
python3 tools/probe.py 15k --tag trial-01 --run --base-url "$API_BASE"
python3 tools/probe.py 33k --run --base-url "$API_BASE"
```

1. 先用小请求预热。每组保持相同引擎、模型、思考参数和功耗设置。单路、温度 0、seed 27。冷读要换提示前缀并核实日志中 `0 reused`，续聊另测。
2. 可用预设 15k、33k、83k、242k、498k、1m。名称是近似长度，实际值取服务返回的 token 计数。1m 约发送 1.94 MB JSON，历史耗时超过 16 分钟。新客户端仅复现请求和字段校验，采用非流式总耗时，不能直接测出引擎 prefill。
3. 读取引擎日志中 `prompt … tokens = … reused + … read in … ms` 一行，按新读入 token 数除以读取秒数。预填充、思考和可见输出分别计时。若测首字时间，使用流式接口，从发送请求到第一个含正文、推理或工具调用的事件。
4. 工具支持 [synthetic.json](../data/synthetic.json) 中 43 道带 expected 的 JSON 题。两道代码题、两道工具题、争议题以及图片只保留历史测量范围或题目，不由工具自动执行。JSON 评分允许提取 Markdown 围栏内的对象。合成答案不代表生产场景。

## 两个容易混淆的问题

**短输入分支。** 在 256K Q4 的 36 题集上，双卡关闭和开启 DFlash2 都是 25/36，正文与工具调用一致。单卡两组都是 35/36。关闭 DFlash2 时同时移除 MTP 草稿设置，关闭后缀和查找草稿，日志确认草稿提议为零。在固定专家预算下，仅回退旧 QSA 是 24/36，仅增大输出预算是 25/36，让主卡独自预填充或启用 `--short-read 256` 都达到 35/36。该选项对至多 256 个新文本 token 的片段使用解码窗口。这个实验定位了可规避的路径，未证明具体算子存在缺陷。

**跨卡收益。** 242,702 token 检索在单卡、双卡默认主机中转、双卡逐行中转、双卡 P2P 的端到端时间分别为 174.33、130.09、208.06、114.87 秒。固定双卡专家分布，`STRATA_PEER_NO_P2P=1` 选择主机中转，额外设置 `STRATA_PF_PEER_SUMS=0` 切到逐行中转。两个基准传输和归约策略不同。默认中转在两道短题返回 NaN。这里没有物理禁用 NVLink，也没有测到纯 PCIe P2P 的对照。

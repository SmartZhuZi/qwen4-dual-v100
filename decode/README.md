# 双 V100 生成加速实验

[完整报告和复现步骤](tp/README.md) · [七组数据](tp/summary.csv) · [逐题比较](tp/compare.html)

- [decode](decode/) 包含 RD32 专家内核兼容实现。
- [fast](fast/) 包含 Q8_0 两行投影内核及补丁生成器。
- [tp](tp/) 包含双卡分工、跨卡同步、微基准、完整模型对照和公开统计。请从 [rebuild.sh](tp/rebuild.sh) 开始构建，保留目录结构。

这些修改针对固定版本的 Strata-V100。实验均保留主模型验证，线上仍用原版。

## 后续实验

[MoE 专家分片与写回](moe250/README.md) 和 [DFlash2 调度与前瞻](df250/README.md) 均以上轮为对照。每个目录中运行 `python3 check.py` 复核 CSV，运行 `node check_dashboard.js` 验证离线面板。构建从该轮的 rebuild.sh 开始，保留整个 decode 目录，包含公共的 moe 核心实现。各轮的版本字母只在本轮内有效。

[动态草稿词表与 Prefill 融合](flex/README.md) 承接 DFlash2 自适应窗口实验。H 版使用 strata-flex 和 [独立配置模板](../configs/q5-flex-h.json)。

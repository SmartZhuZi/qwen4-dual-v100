# NVLink、散热和功耗

[原始相对时间序列](../data/telemetry/) · [推理功耗对照](../data/power.csv) · [NVIDIA DCGM 计数定义](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)

两块 V100 SXM2 共用一块转接板，水冷。六条双向链路在线。通过 `nvidia-smi nvlink -R` 确认 GPU0 Link 4 对应 GPU1 Link 4。其他端口不一定同号。

## 不同负载的结果

| 工况 | 持续时间 | 双向有效 GB/s | 已验证 TB | 新增 FLIT CRC | 新增 Replay |
|---|---:|---:|---:|---:|---:|
| D，200 W 上限，双向写入 | 600 s | 227.394 | 136.44 | 0 | 0 |
| E，300 W 上限，重装前 | 487 s 已完成，488 s 停测 | 123.256 | 60.03 | 4 | 1 |
| E，重新安装后 | 600 s | 130.909 | 78.55 | 0 | 0 |
| E，搬迁后 | 600 s | 129.329 | 77.60 | 0 | 0 |

D 每轮两卡各写入对端 256 MiB，按轮次和方向生成不同的 32 位整数模式，双端同步后逐字检查。E 改用独立 CUDA 流做双向 PeerAsync 拷贝，每卡每轮并发两次 4096 阶 FP16 矩阵乘法、FP32 累加。校验的是通信数据。有效带宽包含生成、同步和校验开销，D 与 E 的传输实现及负载不同，不能仅据差异推算计算开销。

初次 E 在第 233 秒采到 GPU0 Link 4 的 FLIT 增量，第 485 和 488 秒采到 GPU1 端增量，随后 GPU0 出现一次 Replay。GPU1 后段显存曾达 84°C 并观察到软件热降频。重装后显存峰值为 71°C，搬迁后为 83°C。初温、安装和环境同时变化，不能单独归因于硅脂或 PCB 形变。

## 推理也要看计数增量

在后续 300 W 分层长读期间，GPU0 Link 4 接收端累计增加了 19 次 FLIT CRC，未见数据 CRC、Replay、Recovery 或 ECC 新增。出现错误的确切秒数没有记录。此前通过 600 秒合成压测仍不足以覆盖这种持续双卡计算负载。接收方向只能定位到 GPU1 发往 GPU0 的链路，无法据此判定哪个部件损坏。

250 W 限制下，约 198 秒的推理复测中该计数保持 19 → 19，约 15K 预填充中位数从 4,018.7 降至 3,945.0 tok/s。约 499K 和 243K 冷读分别从 3,994.9 和 4,694.8 降至 3,903.4 和 4,553.2 tok/s。单轮零增量不保证长期稳定。没有清零计数，也没有用采样瞬时功耗代替驱动设置的功耗上限。

```sh
nvidia-smi topo -m
nvidia-smi nvlink -s
nvidia-smi nvlink -R
nvidia-smi nvlink -e
nvidia-smi -q -d TEMPERATURE,PERFORMANCE,POWER
```

需要 FLIT 与 Data 分项时使用 NVML 的 nvmlDeviceGetNvLinkErrorCounter，按设备和链路读取四类计数。每轮记录前后快照，不能跨重启计算差值。测试使用的保守停测条件包括核心 80°C、显存 85°C、通信校验失败或出现新的 Replay、Recovery、Data CRC、不可纠正 ECC。早期 E 没有全程记录显存温度，后续才补齐。上述阈值是本机实验选择，非厂商通用安全额定值。出现持续异常时先停止负载并核查连接和散热。

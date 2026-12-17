# Qwen4-35B-A3B on two 16 GiB V100 SXM2 GPUs

[中文主页](../README.md) · [Measurements](../data/) · [Configuration templates](../configs/) · [Kernel patch](../patches/)

Single-host engineering notes using Strata 0.1.77 on Volta, six NVLinks and a Q4 DFlash2 draft model. All timings are for single-stream inference. The measurements cover different points in the tuning process.

- **Dynamic draft vocabulary, 2026-12-17.** [Trial H](../configs/q5-flex-h.json) keeps a 32K shortlist with 1,024 recent-token slots and falls back to the original 106,299-token draft head. Throughput reached 260.78 tokens/s over 56 requests, up 16.60% from stock and 0.44% from P. Python improved by 7.08% over P while Chinese prose slowed by 1.37%. All 59 outputs matched the reference. [Results and build instructions](../decode/flex/README.md).
- **MoE and DFlash2, 2026-12-17.** [Expert sharding](../decode/moe250/README.md) reached 258.65 tokens/s. [Adaptive draft windows](../decode/df250/README.md) reached 259.40 tokens/s, 16.06% above stock and 0.45% above the sharded control in that run. All seven variants matched the reference on 59 deterministic outputs. The reference itself solved only one of three additional high-effort tasks. Neither experiment met the 40% speed target. [Seppia review](seppia/README.md) covers external results and memory estimates.
- **Layer-parallel decode, 2026-12-16.** Across 56 single-stream requests, the fastest variant reached 250.25 tokens/s, up 12.15% from the stock 223.14 and 5.95% from the previous 236.21. It runs gate projections on the other GPU while the owning GPU computes QKV, and splits both output heads by row. All seven runs scored 53/54, with identical recorded outputs on the two additional long generations as well. End-to-end time fell 4.76%. The experiment missed the 40% throughput target. The original engine remains deployed. [Report and build instructions](../decode/tp/README.md) · [Results](../decode/tp/summary.csv)
- **Quantization.** Q5_K_XL kept all 10,240 experts in VRAM and streamed 204.25 tokens/s over 54 requests, compared with 215.96 for Q4 and 101.51 for Q8. Q8 held 7,072 experts. These include reasoning tokens. One ambiguous integer-rounding case is flagged in the dataset.
- **Context.** The 1M peer-expert profile retrieved three fields in 1,017,660 fresh input tokens, taking 992 seconds end to end. This is one retrieval example, not a general long-context quality benchmark.
- **Prefill.** Switching to a 21/19 layer split with 4,096-token chunks increased median cold 15K throughput from 2,332 to 4,019 tokens/s. One 566-token follow-up slowed from 718 to 851 ms. At 498,531 tokens, prefill dropped from 336.73 to 124.79 seconds.
- **Reliability.** GPU0 recorded 19 receive FLIT CRC errors on Link 4 during the 300 W long-input run. At 250 W per card the same counter stayed at 19. This single run does not establish a permanent fix.

Run `python3 tools/report.py` offline. To check a compatible server, set `QWEN_API_KEY` in the environment if needed and run `python3 tools/probe.py 15k --run --base-url "$API_BASE"`, where the base ends in `/v1`. Only synthetic data is sent. The probe reports wall time and scores JSON fields. Use engine logs for prefill speed. Never execute model-generated code from an untrusted endpoint.

## CPU image encoding

The [AVX2 vision patch and benchmark](../vision/README.md) use a separate upstream commit from the text engine. Eleven synthetic images took 89.963 seconds with eight stock threads, 67.486 seconds with eight patched threads and 57.274 seconds with twelve patched threads. Each image produced identical feature bytes across those runs. No GPU or image-cache hits contributed to these timings.

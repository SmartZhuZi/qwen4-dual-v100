# Muse Glimmer 1.5 30B 在双 V100 上的 Tree-16 实验

在两张 Tesla V100 SXM2 16 GiB 上，同一份程序、相同的目标采样器和种子，切换线性 DFlash-2 和固定树。三题各跑一次，合计生成 2,389 个 token。树形版解码从 71.28 提高到 76.05 tok/s，含输入的全程从 204.22 缩短到 201.98 秒。**没有稳定达到 100 tok/s。**

|合成 Agent 任务|输入 token|线性 tok/s|树形 tok/s|备选命中 / 树形轮次|
|---|---:|---:|---:|---:|
|工具调用|51,936|144.7|111.3|3 / 16|
|编程|52,480|73.1|79.9|93 / 257|
|诊断|54,028|66.9|71.0|78 / 325|

三题均为零复用，先跑树形组再跑线性组。温度 0.6，seed 137，推理强度 high。输出正文、工具参数、思考哈希与用量一致。两版编程结果均通过 9,331 组检查。工具题只比对调用参数。短题里有一道中文采样题在同一种子下措辞不同。额外复算的 3,008 个内部位置没有目标 token 分歧，但复算会重写缓存，无法据此保证跨轮回写无误。图片历史变化的场景也仍需回归。

[结果 CSV](results.csv) 中 chain 和 tree 是上述正式长题。ctest 和 treetest 是加入复算开关前的短题，treeaudit 包含额外重算，不能计入速度对照。这里只验证了 1,048,576 的配置上限，最长实际输入为 54,028。

## 构建

补丁相对 [Strata PR 11004](https://github.com/Niko1221/Strata/pull/11004) 的特定提交。已验证的环境为 Linux、CUDA 12.9、CMake 3.31。以下命令从本目录执行，使用新的 Strata 工作目录。

```bash
set -eu
patches="$PWD"
git clone --no-checkout https://github.com/Niko1221/Strata.git strata-tree16
cd strata-tree16
git fetch origin bd8b7df2d235915e6ed3e74f062620fe360eb5c1
git checkout --detach bd8b7df2d235915e6ed3e74f062620fe360eb5c1
git apply "$patches/01-dual-sm70.patch"
git apply "$patches/02-tree16.patch"
sha256sum -c "$patches/source.sha256"
cmake -S engine/src/glimmer -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70-real
cmake --build build --target strata-glimmer -j 4
```

## 配置与复现

仅针对单请求、双 SM70、全 GPU 层分配、FP16 全局及滑窗 KV 测过。权重使用 UD-Q4_K_XL、DFlash-2 Q4_K_M、BF16 mmproj。每卡功耗上限 250 W。首个补丁包含双卡重排、Split-K、流水线、图片前缀复用及 CUDA1 分块视觉编码，视觉路径假定第二张卡可用。

```bash
export GLIMMER_VOLTA_TC=1 GLIMMER_TC_SWA=1 GLIMMER_KV_SPLITS_T16=32 NCXV_THREADS=4
export GLIMMER_SPEC_MODE=ze
unset LAB_TREE_AUDIT LAB_ADAPT LAB_BETA_HALF LAB_TREE16
# 线性组保留上述设置。树形组在重新启动前额外设置
export LAB_TREE16=1
```

用 Strata 服务加载构建出的 strata-glimmer，传入相同的模型、草稿、视觉投影及以下参数。两组分别启动，禁用后缀预测和额外动态验证。LAB_TREE_AUDIT=1 仅用于逐轮复算。LAB 开关以变量存在为准，关闭时请移除变量。

```text
--gpus 2 --max-context 1048576 --kv fp16 --kv-swa fp16 --prefill-chunk 512
--cpu-ffn 0 --suffix 0 --host-selector 0 --draft-k 15 --vision-mode gpu --image-cache-disk-mib 0
```

bench.py 使用本机 Strata OpenAI 兼容服务和 /metrics，读取环境变量 STRATA_API_KEY。独占测试端口，避免其他并发请求改变最新一条指标。以下端口为示例。图片用从左至右红蓝绿的 224 像素方形色条图。

```bash
python3 mask_check.py
python3 bench.py 18876 smoke
python3 bench.py 18876 image /path/to/rgb224.png
python3 bench.py 18876 agent
```

## 实现与来源

每轮共 16 行，包含锚点、9 个连续候选及前 6 个深度各一个次选叶节点。两卡按逻辑深度计算 RoPE，用祖先掩码限制注意力。叶节点命中后搬回各自的 K/V 和草稿卡的中间特征。主路径缩短可能拖慢连续命中率较高的任务。固定树与 [#12041](https://github.com/Niko1221/Strata/pull/12041) 的动态搜索实现不同。

基于 [Strata](https://github.com/Niko1221/Strata) 和 [Volta 注意力内核](https://github.com/Niko1221/Strata/blob/64056e7d70b1a39ab2a69bb5bb33896e881a7bfd/engine/src/glimmer/glimmer_attn70.cuh)，保留内核原作者署名，见 [MIT 许可](STRATA-LICENSE)。基础改动参考 [#11757](https://github.com/Niko1221/Strata/pull/11757)、[#11011](https://github.com/Niko1221/Strata/pull/11011)、[#11672](https://github.com/Niko1221/Strata/pull/11672) 和 [#11743](https://github.com/Niko1221/Strata/pull/11743)。

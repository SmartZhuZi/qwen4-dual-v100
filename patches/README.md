# Volta QSA 行块修正

适用源为 [Strata-V100 eeb6216](https://github.com/akmarwah03/Strata-V100/tree/eeb6216f7a271c75fca2bc40a887e3f439cc6a27)。[上游 MIT 声明](LICENSE-Strata)适用于补丁中的上游代码。

在 `prompt_attn_v70_kernel` 中，这个模型每个 KV 头对应 8 个查询头，实际只有一个行块。旧循环却固定迭代两个块，可能访问超出局部数组边界的元素。[补丁](volta-qsa-krb.patch)让临时数组和五个循环统一按 `kRB` 定界。

在干净的上游工作副本中执行，先设置补丁的绝对路径。不同提交要先检查是否已包含修正。

```sh
git clone https://github.com/akmarwah03/Strata-V100.git
cd Strata-V100
git checkout --detach eeb6216f7a271c75fca2bc40a887e3f439cc6a27
git apply --check "$PATCH"
git apply "$PATCH"
git hash-object engine/src/kernels/cuda/qsa_prompt_attn.cu
```

| 源文件 | Git blob |
|---|---|
| 应用前 | `8b1a4dbaf440d116a492bb412595fd91e5d11ecf` |
| 应用后 | `98ed46788a7269fd4414437b1b764160825ecf8c` |

已在上述公开提交的源文件上验证补丁。按上游 Volta 构建说明重编译，保留旧二进制并分别检查短答、代码、工具调用和长文检索。实验所用修正版二进制 SHA-256 为 `72376b40dd3efa4afd1c26cad63623416097365e9cc6b960c5af315f4fa6f236`，不同构建环境生成的文件可能不同。

这次越界修正和之后的短输入准确率问题要分开看。后者发生在已应用补丁的版本上，换回旧注意力路径并未恢复整套题的得分。参见 [DFlash2 对照](../docs/reproduce.md)。

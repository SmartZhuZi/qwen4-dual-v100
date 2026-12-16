#!/bin/bash
set -euo pipefail
src=$1
build=$2
k="$src/engine/src/kernels/cuda"
flags=(-O3 -DNDEBUG -std=c++20 -arch=sm_70 -DSTRATA_CUBLASLT_MXFP8=1 -DSTRATA_EXPERIMENTAL_SM60=1 -DSTRATA_HAVE_DFLASH2=1 -DSTRATA_KV_FP8=1 -DSTRATA_Q4_OPT=1 -DSTRATA_Q6K_EXPERTS=1 -DSTRATA_VERIFY_MAX_T=8 -DSTRATA_WITH_LOOP=1 -I"$build/strata_geometry" -I"$src/engine/third_party/ggml" -I"$src/engine/include" -I"$k")
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}

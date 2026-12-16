set -eu
source ../fast/flags.sh
"$nvcc" "${flags[@]}" --use_fast_math bench.cu split.o ../fast/full.o "$build/libstrata_kernels.a" "$build/libstrata_core.a" "$build/libstrata_pf_fp4.a" -lcublas -lcublasLt -lcuda -o bench

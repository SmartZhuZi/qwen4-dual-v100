set -eu
source ../fast/flags.sh
python3 gatebench.py "$src"
nice -n 10 "$nvcc" "${flags[@]}" -DSTRATA_PREFILL_FUSED=1 -DSTRATA_NATIVE_EXPERTS=1 gatebench.cpp qsa.o -Xlinker --start-group "$build/libstrata_prefill.a" "$build/libstrata_core.a" "$build/libstrata_kernels.a" "$build/libstrata_pf_fp4.a" "$build/libstrata_engine.a" "$build/libstrata_pf_own.a" -Xlinker --end-group -lcublas -lcublasLt -lcuda -o gatebench

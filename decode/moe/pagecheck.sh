set -eu
source ../fast/flags.sh
nice -n 10 "$nvcc" "${flags[@]}" pagecheck.cu relocate.o swap.o -Xlinker --start-group "$build/libstrata_engine.a" "$build/libstrata_core.a" "$build/libstrata_kernels.a" "$build/libstrata_pf_fp4.a" -Xlinker --end-group -lcublas -lcublasLt -lcuda -o pagecheck

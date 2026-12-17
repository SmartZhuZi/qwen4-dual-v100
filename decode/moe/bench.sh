set -eu
source ../fast/flags.sh
symbol=$(sed -n 's/^symbol=//p' make.sh)
python3 micro.py
nice -n 12 "$nvcc" "${flags[@]}" micro.cu moe.o -Xlinker --wrap="$symbol" "$build/libstrata_kernels.a" "$build/libstrata_core.a" "$build/libstrata_pf_fp4.a" -lcublas -lcublasLt -lcuda -o micro

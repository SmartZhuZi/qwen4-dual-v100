set -eu
source ../fast/flags.sh
symbol=$(sed -n 's/^symbol=//p' ../moe/make.sh)
python3 kernel.py
nice -n 12 "$nvcc" "${flags[@]}" -I../decode -DSYMBOL="\"$symbol\"" -c k.cu -o k.o
nice -n 12 "$nvcc" "${flags[@]}" kmicro.cu k.o -Xlinker --wrap="$symbol" "$build/libstrata_kernels.a" "$build/libstrata_core.a" "$build/libstrata_pf_fp4.a" -lcublas -lcublasLt -lcuda -o kmicro
python3 link.py "$build"

set -eu
source ../fast/flags.sh
symbol=$(sed -n 's/^symbol=//p' make.sh)
python3 fast.py
nice -n 12 "$nvcc" "${flags[@]}" -I../decode -DSYMBOL="\"$symbol\"" -c fast.cu -o fast.o
nice -n 12 "$nvcc" "${flags[@]}" fastmicro.cu fast.o -Xlinker --wrap="$symbol" "$build/libstrata_kernels.a" "$build/libstrata_core.a" "$build/libstrata_pf_fp4.a" -lcublas -lcublasLt -lcuda -o fastmicro
sed 's/\.\/micro /\.\/fastmicro /' micro.sh > fastmicro.sh
python3 fastlink.py "$build"

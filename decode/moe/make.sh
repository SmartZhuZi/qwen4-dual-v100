set -eu
source ../fast/flags.sh
symbol=_ZN6strata7kernels21native_expert_groupedERKNS0_18NativeExpertLayoutEPKyPKiS7_S7_S7_llPKvPvPfSA_l
python3 inject.py
nice -n 12 "$nvcc" "${flags[@]}" -I../decode -DSYMBOL="\"$symbol\"" -c moe.cu -o moe.o
python3 link.py "$build"

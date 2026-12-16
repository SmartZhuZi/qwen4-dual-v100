#!/bin/bash
set -eu
src=$1;build=$2
symbol=_ZN6strata7kernels21native_expert_groupedERKNS0_18NativeExpertLayoutEPKyPKiS7_S7_S7_llPKvPvPfSA_l
cp ../flags.sh flags.sh
source flags.sh
head -1729 "$k/iq_kernels.cu" >prefix.cuh
"$nvcc" "${flags[@]}" -DSYMBOL="\"$symbol\"" -Xptxas=-v -c decode.cu -o decode.o
sed "s/strata-experimental/strata-decode/;s/\[str(Path('full.o')/['-Wl,--wrap=$symbol',str(Path('decode.o')/" ../link.py >link.py
python3 link.py "$build"

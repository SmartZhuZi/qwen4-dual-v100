#!/bin/bash
set -eu
src=$1;build=$2
python3 inject.py "$src"
cp ../flags.sh flags.sh
source flags.sh
nice -n 14 "$nvcc" "${flags[@]}" --use_fast_math -c native_mmvq.cu -o full.o
python3 ../link.py "$build"

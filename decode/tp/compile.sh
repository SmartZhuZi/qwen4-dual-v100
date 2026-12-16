set -eu
source ../fast/flags.sh
python3 part.py
nice -n 10 "$nvcc" "${flags[@]}" --use_fast_math -diag-suppress=128 -c split.cu -o split.o
python3 link.py "$build"

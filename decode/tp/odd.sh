set -eu
source ../fast/flags.sh
python3 control.py
nice -n 10 "$nvcc" "${flags[@]}" --use_fast_math -diag-suppress=128 -c control.cu -o control.o
sed 's/bench2.cu extended.o/odd.cu control.o/;s/-o bench2$/-o odd/' bench2.sh >oddlink.sh
bash oddlink.sh "$src" "$build"

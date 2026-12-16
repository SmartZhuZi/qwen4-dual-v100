set -eu
source ../fast/flags.sh
python3 extend.py
nice -n 11 "$nvcc" "${flags[@]}" --use_fast_math -diag-suppress=128 -c extended.cu -o extended.o
python3 link2.py "$build"
sed 's/bench.cu split.o/bench2.cu extended.o/;s/-o bench$/-o bench2/' bench.sh >bench2.sh
bash bench2.sh "$src" "$build"

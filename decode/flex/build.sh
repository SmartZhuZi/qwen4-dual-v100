set -eu
source ../fast/flags.sh
nice -n 10 "$nvcc" "${flags[@]}" -c pair.cu -o pair.o
python3 prefill.py "$src" "$build"
python3 draft.py "$src" "$build"
python3 link.py "$build"

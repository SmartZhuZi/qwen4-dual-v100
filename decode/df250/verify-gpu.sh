set -eu
source ../fast/flags.sh
nice -n 15 "$nvcc" "${flags[@]}" test_selector.cu -o test-selector

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
src=$(realpath "$1")
build=$(realpath "$2")
here=$PWD
head -2 build-inputs.sha256 | sha256sum -c -
(cd "$src"; tail -1 "$here/build-inputs.sha256" | sha256sum -c -)
if [[ ${3:-} == --check ]];then
  bash ../moe/rebuild.sh "$src" "$build" --check
  git -C "$src" apply --check "$PWD/selector.patch"
  c++ -std=c++20 -fsyntax-only test.cpp
  exit
fi
here=$PWD
log=$(mktemp)
bash ../moe/rebuild.sh "$src" "$build" | tee "$log"
out=$(grep -E '^/.*/moe[.][a-zA-Z0-9]+$' "$log" | tail -1)
test -n "$out" && test -f "$out/moe/fast.o"
mkdir "$out/df250"
cp build.py gpu.py test.cpp test_selector.cu verify-gpu.sh controller.hpp lookahead.cuh "$out/df250/"
cd "$out/df250"
sed -n '3p' "$here/build-inputs.sha256" | sha256sum -c -
c++ -std=c++20 -O2 test.cpp -o test
./test
python3 build.py "$src" "$build"
python3 gpu.py "$src" "$build"
bash verify-gpu.sh "$src" "$build"
for p in selector.patch window.patch;do cmp "$p" "$here/$p";done
echo "Binaries in $out/df250"

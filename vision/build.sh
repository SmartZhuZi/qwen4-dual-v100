#!/usr/bin/env bash
# Usage: bash build.sh /path/to/Strata /path/to/new-output
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=$(cd "${1:?Pass a local Strata checkout}" && pwd)
out=${2:?Pass a new output directory}
commit=18d4670a1a0bd08a683dfff98c446feaa86dc739
mkdir "$out"
out=$(cd "$out" && pwd)
mkdir "$out/src"
git -C "$src" archive "$commit" terminal/tools/vision engine/include engine/cmake engine/third_party/stb | tar -x -C "$out/src"
cd "$out/src"
git apply --check "$here/vision.patch"
git apply "$here/vision.patch"
cmake -S terminal/tools/vision -B "$out/build" -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=OFF -DSTRATA_VISION_CUDA=OFF
cmake --build "$out/build" --target strata-vision -j 4
echo "$out/build/bin/strata-vision"

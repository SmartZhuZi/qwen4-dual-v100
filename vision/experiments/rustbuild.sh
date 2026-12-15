#!/usr/bin/env bash
set -euo pipefail
# Run after build.sh. This does not modify the selected C++ build.
here=$(cd "$(dirname "$0")" && pwd)
cd "${1:?Pass the build.sh output directory}"
s=src/terminal/tools/vision
cp "$s/own/vit_cpu.cpp" rustvit.cpp
patch rustvit.cpp < "$here/rust.patch"
rustc --crate-type lib --emit obj -C opt-level=3 -C target-cpu=haswell -C panic=abort "$here/kernels.rs" -o kernels.o
g++ -O3 -DNDEBUG -I"$s/own" -c rustvit.cpp -o rustvit.o
g++ build/CMakeFiles/strata-vision.dir/strata_vision.cpp.o rustvit.o kernels.o build/own/libstrata_vit_own.a -o rustvit

#!/usr/bin/env bash
# Build only in a disposable copy. No changes to the model or the existing build.
set -euo pipefail
cd "$(dirname "$0")"
src=$(realpath "${1:?Strata-V100 source}")
build=$(realpath "${2:?Prebuilt QSA-fixed CMake tree}")
here=$PWD
(cd "$src";sha256sum -c "$here/source.sha256")
git -C "$src" apply --check "$here/relocate.patch" "$here/generate.patch"
if [[ ${3:-} == --check ]];then exit;fi
out=$(mktemp -d "${TMPDIR:-/tmp}/moe.XXXXXXXX")
echo "$out"
mkdir "$out"/{moe,fast,tp,decode}
cp ../{flags.sh,link.py} "$out/"
cp ../decode/{make.sh,decode.cu,bench.cu} "$out/decode/"
cp ../fast/{build.sh,inject.py,unroll.cuh} "$out/fast/"
cp ../tp/{split.cu,part.py,verify.py,draft.py,link.py,compile.sh,bench.cu,bench.sh,extend.py,extended.sh} "$out/tp/"
cp {*.py,*.inc,*.sh,swap.cu,pagecheck.cu} "$out/moe/"
(cd "$out/decode";bash make.sh "$src" "$build")
(cd "$out/fast";bash build.sh "$src" "$build")
(cd "$out/tp";python3 verify.py "$src" "$build";python3 draft.py "$src" "$build";bash compile.sh "$src" "$build";bash extended.sh "$src" "$build")
cd "$out/moe"
python3 generate.py "$src" "$build"
bash make.sh "$src" "$build"
bash bench.sh "$src" "$build"
python3 local_read.py "$src" "$build"
python3 relocate.py "$src" "$build"
/usr/local/cuda/bin/nvcc -O3 -arch=sm_70 -c swap.cu -o swap.o
bash pagecheck.sh "$src" "$build"
bash fast.sh "$src" "$build"
for p in generate.patch expert_cache.patch relocate.patch verify.patch;do cmp "$p" "$here/$p";done
sha256sum strata-ep strata-switch

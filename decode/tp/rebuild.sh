#!/usr/bin/env bash
# Off-tree only. Input is an existing build of Strata-V100 with the QSA fix.
set -euo pipefail
src=$(realpath "${1:?supply the Strata-V100 source root}")
build=$(realpath "${2:?supply the matching CMake build directory}")
cd "$(dirname "$0")"
here=$PWD
(cd "$src" && sha256sum -c "$here/source.sha256")
git -C "$src" apply --check "$here/verify.patch" "$here/draft.patch" "$here/../fast/q8-fixed.patch"
if [[ ${3:-} == --check ]]; then exit 0; fi
out=$(mktemp -d "${TMPDIR:-/tmp}/tp-rebuild.XXXXXXXX")
echo "Building in $out"
mkdir "$out"/{fast,decode,tp}
cp ../{flags.sh,link.py} "$out/"
cp ../decode/{decode.cu,make.sh} "$out/decode/"
cp ../fast/{build.sh,inject.py,unroll.cuh} "$out/fast/"
cp {split.cu,part.py,verify.py,draft.py,link.py,compile.sh,bench.cu,bench.sh,extend.py,extended.sh,control.py,odd.sh} "$out/tp/"
(cd "$out/decode"; bash make.sh "$src" "$build")
(cd "$out/fast"; bash build.sh "$src" "$build")
cd "$out/tp"
python3 verify.py "$src" "$build"
python3 draft.py "$src" "$build"
bash compile.sh "$src" "$build"
bash bench.sh "$src" "$build"
bash extended.sh "$src" "$build"
bash odd.sh "$src" "$build"
for i in verify.patch draft.patch extended.cu bench2.cu; do cmp "$i" "$here/$i"; done
cmp ../fast/q8-fixed.patch "$here/../fast/q8-fixed.patch"
sha256sum strata-tp strata-gate

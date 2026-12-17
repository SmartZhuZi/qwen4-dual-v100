#!/usr/bin/env bash
# Dedicated Volta test binaries only. Leave the supplied tree and its build untouched.
set -euo pipefail
cd "$(dirname "$0")"
src=$(realpath "$1")
build=$(realpath "$2")
here=$PWD
(cd "$src";head -3 "$here/source.sha256" | sha256sum -c -)
git -C "$src" apply --check "$here/prefill.patch" "$here/gate.patch"
if [[ ${3:-} == --check ]]; then
  bash ../df250/rebuild.sh "$src" "$build" --check
  exit
fi
log=$(mktemp)
bash ../df250/rebuild.sh "$src" "$build" | tee "$log"
out=$(grep -E '^/.*/moe[.][a-zA-Z0-9]+$' "$log" | tail -1)
test -n "$out" && test -f "$out/df250/controller.o"
mkdir "$out/flex"
cp {pair.cu,pair.inc,flex.inc,build.sh,draft.py,prefill.py,link.py,bench.sh,micro.cu,gate.py,gatebench.sh,gatebench.py,gatebench.inc} "$out/flex/"
cd "$out/flex"
sed -n '4p' "$here/source.sha256" | sha256sum -c -
bash build.sh "$src" "$build"
bash bench.sh "$src" "$build"
python3 gate.py "$src" "$build"
bash gatebench.sh "$src" "$build"
for p in prefill.patch flex.patch gate.patch;do cmp "$p" "$here/$p";done
sha256sum strata-flex strata-gate70

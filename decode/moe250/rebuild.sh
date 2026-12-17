#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ${3:-} == --check ]];then
  bash ../moe/rebuild.sh "$1" "$2" --check
  sha256sum -c code.sha256
  exit
fi
src=$(realpath "$1")
build=$(realpath "$2")
log=$(mktemp)
bash ../moe/rebuild.sh "$src" "$build" | tee "$log"
out=$(grep -E '^/.*/moe[.][a-zA-Z0-9]+$' "$log" | tail -1)
test -n "$out" && test -f "$out/moe/fast.o"
mkdir "$out/moe250"
cp build.sh kernel.py link.py code.sha256 "$out/moe250/"
cd "$out/moe250"
bash build.sh "$src" "$build"
sha256sum -c code.sha256
echo "Binaries in $out/moe250 and $out/moe"

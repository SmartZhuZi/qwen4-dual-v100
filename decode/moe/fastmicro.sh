#!/bin/bash
set -euo pipefail
model=$1
echo 'owner,type,width,pattern,groups,peer_rows,checked,local_us,ep_us'
for dev in 0 1;do
 for layer in 15 32;do
  read -r ty gu up down < <(awk -v layer="$layer" '$1==layer && $3==14{print $2,$6,$7,$8}' "$model/pack-trunk40/native_experts.txt")
  timeout 35 ./fastmicro "$model/trunk40.gguf" "$gu" "$up" "$down" "$dev" "$ty"
 done
done

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 stats.py Afullcaplong Cfullcaplong Hfullcaplong Tfullcaplong Efullcaplong Gfullcaplong Xfullcaplong
python3 validate.py
python3 compare_runtime.py
python3 monitor.py run.mon extra.mon
python3 micro_summary.py micro.csv micro2.csv odd.csv
python3 overlap.py
if test -e model.sqlite; then python3 model_trace.py model.sqlite; fi
python3 gate.py

#!/bin/zsh
# Mac GPU queue: after queue_chart_K.sh, trajectory credit with 8, 10 and 12 corrupted steps, then redraw chart K.
# Safe to rerun: finished runs are skipped and partial ones resume.
cd "${0:A:h:h}" || exit 1
say() { echo "[$(date '+%m-%d %H:%M')] $*"; }
say "waiting for the chart K queue"
while pgrep -f 'queue_chart_K.sh|length_gen2.(lowgate|grpo|direct_grpo|plot_pres)( |$)' >/dev/null; do sleep 10; done
.venv/bin/python -m length_gen2.lowgate kdose &&
uv run --no-project --with matplotlib --with numpy python -m length_gen2.plot_pres K1600 &&
say "ALL FINISHED" || { say "FAILED"; exit 1; }

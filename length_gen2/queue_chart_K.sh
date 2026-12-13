#!/bin/zsh
# Mac GPU queue: waits for direct-answer GRPO, then chart K to 1600 iterations. Safe to rerun: partial runs resume.
cd "${0:A:h:h}" || exit 1
say() { echo "[$(date '+%m-%d %H:%M')] $*"; }
say "waiting for direct-answer GRPO"
while pgrep -f 'length_gen2.(lowgate|grpo|direct_grpo)( |$)' >/dev/null; do sleep 10; done
.venv/bin/python -m length_gen2.lowgate chartK &&
uv run --no-project --with matplotlib --with numpy python -m length_gen2.plot_pres K1600 &&
say "ALL FINISHED" || { say "FAILED"; exit 1; }

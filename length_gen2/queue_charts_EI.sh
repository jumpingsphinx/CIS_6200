#!/bin/zsh
# Mac GPU queue: waits for the running `lowgate extend`, then chart E (19-23 swaps, direct-answer model), then chart I to 1600.
# Safe to rerun: finished GRPO jobs are skipped and partial ones resume.
cd "${0:A:h:h}" || exit 1
PY=.venv/bin/python
plot() { uv run --no-project --with matplotlib --with numpy python -m "$@"; }
say() { echo "[$(date '+%m-%d %H:%M')] $*"; }
$PY -c 'import torch,sys; sys.exit(not torch.backends.mps.is_available())' || { say "Mac GPU not available"; exit 1; }
say "waiting for the current queue"
while pgrep -f 'length_gen2.(lowgate|grpo) ' >/dev/null || { [[ -n $1 ]] && kill -0 $1 2>/dev/null; }; do sleep 20; done
fail=0
step() { say "start: $*"; "$@" && say "done: $*" || { say "FAILED: $*"; fail=1; return 1; }; }
step $PY -m length_gen2.lowgate extend          # no-op unless the first queue stopped early
step $PY -m length_gen2.lengthgap extend && step $PY -m length_gen2.direct --device mps && step plot length_gen2.lengthgap plot
step $PY -m length_gen2.lowgate chartI && step plot length_gen2.plot_pres I1600
say "ALL FINISHED, failures: $fail"
exit $fail

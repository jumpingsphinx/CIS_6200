#!/bin/zsh
# Task pools for the horizon sweep (floor_div blind, seed 0), cached as pickles in runs/pools for
# upload to the Modal volume (code_rl/modal_grpo.py). About 2 min; H = 16 is most of it.
cd "$(dirname "$0")/.."
gen() {  # n H seed
  PYTHONPATH=. .venv/bin/python -c "
import time; from code_rl import grpo; t=time.time()
p=grpo.make_pool($1, $2, $3, 'floor_div', 'runs/pools'); print('H', $2, 'n', len(p), 'seed', $3, round(time.time()-t), 's', flush=True)"
}
gen 2000 16 0; gen 64 16 999983; gen 2000 8 0; gen 64 8 999983

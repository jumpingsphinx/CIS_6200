# Overnight run notes (2026-10-24 → 25)

Pipeline: `python pipeline.py --H 16 32 8 --seeds 3`, log in `results/pipeline.log`.

## 22:42 — started
- H=16 base model: val CE 0.646 (floor 0.639); kind rates match the teacher (0.80/0.10/0.10, invalid 0.2%).
- H=16 pilot (per_step blind spot, 4000 it): success 0.05 → 0.44 (it 800) → 0.20; pi(OTHER|switch)
  plateaus at 0.45. Budget chosen: 2500 iterations per run.

## 23:55 — fixed a slowdown and restarted
- Symptom: first H=16 signature run took >33 min (expected ~17).
- Cause: the step measuring the blind spot's error on base rollouts generated 8000 rollouts in one
  batch; with the KV cache that is ~3 GB at H=16. On Windows the NVIDIA driver spills to system RAM
  instead of raising OOM, so PyTorch's cache grew into shared memory (3.95 GB dedicated + 28 GB
  shared for the process) and training tensors landed there.
- Fix: `generate()` works in chunks of <=1024 rollouts; pipeline caps PyTorch at 85% of VRAM and
  empties the cache between runs. Test added (chunked == unchunked under argmax sampling).
- After restart: 3.3 GB dedicated, 78 MB shared. Lost: the one in-progress run (~35 min).
  Old log kept as `results/pipeline_run1_slow.log`. No results were affected (only speed).

## 04:15 — H=16 finished (3 seeds, 2500 iterations each, 14.5 min per run)
| credit | bayes | blind_spot | random_flip (matched 4.7%) |
|---|---|---|---|
| per_step | 0.468 ± 0.012 | **0.217 ± 0.008** (peak 0.446) | 0.468 ± 0.012 |
| end_only | 0.468 ± 0.012 | 0.468 ± 0.012 | 0.468 ± 0.012 |
- Ceiling (always follow the filter) 0.468. Per-step blind spot ends at 46% of it; pi(OTHER|switch) 0.43.
- Collapse onset varies a lot by seed (~iteration 400 for one, ~1300 for another); all three had
  plateaued by ~1500, so the 2500 budget covered it.
- End-only: no collapse at all (pi(OTHER|switch) 0.000), unlike the bench (73% of bayes).
- Figure: `results/tf_H16_curves.png`.

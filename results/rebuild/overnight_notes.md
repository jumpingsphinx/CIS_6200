# Overnight run notes (2026-10-24 → 25)

Pipeline: `python pipeline.py --H 16 32 8 --seeds 3`, log in `results/pipeline.log`.

(Paths below are as they were at the time; these files now live in `results/rebuild/`.)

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

## 04:42 — H=32 base model and pilot
- Base model: val CE 0.637 (floor 0.639).
- Pilot (per_step blind spot): success 0.04 → 0.13 by iteration 150, then down to ~0.09; pi(OTHER|switch)
  ~0.35 by iteration 1000. The collapse starts EARLIER than at H=16 (~400-1300) and H=8 (~400).
  Untested idea for the morning: a 32-step episode has ~4x more switch steps per update, so the
  shared network may learn to recognise switches faster.
- 05:34 budget: 3000 iterations (the cap; 90% of the pilot's peak pi 0.44 reached at iteration 2450).
  ~40 min per run -> seed 0 done ~09:45, all of H=32 ~18:00, then H=8 (~1.5 h).
- Runs take 38.6 min; memory stays in VRAM (3.47 GB dedicated, 78 MB shared).

## 09:25 — H=32 seed 0 complete (6 conditions)
| credit | bayes | blind_spot | random_flip (matched) |
|---|---|---|---|
| per_step | 0.231 | **0.090** (peak 0.147) | 0.231 |
| end_only | 0.230 | 0.226 | 0.231 |
- Ceiling 0.246. Per-step blind spot keeps 39% of bayes (H=8 long runs ~53%, H=16 46%).
- No incidents after the 23:55 fix. Seeds 1-2 running; expected finish ~17:10, then H=8.

## 17:19 — H=32 finished (3 seeds, 3000 iterations each, ~39 min per run)
| credit | bayes | blind_spot | random_flip (matched 3.3%) |
|---|---|---|---|
| per_step | 0.231 ± 0.004 | **0.088 ± 0.002** (peak 0.162) | 0.231 ± 0.003 |
| end_only | 0.231 ± 0.003 | 0.225 ± 0.007 | 0.230 ± 0.003 |
- Ceiling 0.246. Per-step blind spot keeps 38% of bayes; pi(OTHER|switch) 0.42.
- 13:00-14:00 runs were ~8% slower: GPU at its 40 W limit with lower clocks (shared CPU/GPU power
  budget); memory placement was unchanged. Not changed (power settings).

## 18:47 — H=8 finished, pipeline done (1500 iterations, 4.2 min per run)
| H | credit | bayes | blind_spot | random_flip | blind/bayes |
|---|---|---|---|---|---|
| 8 | per_step | 0.678 | 0.358 ± 0.021 | 0.678 | 0.53 |
| 8 | end_only | 0.678 | 0.677 | 0.678 | 1.00 |
| 16 | per_step | 0.468 | 0.217 ± 0.008 | 0.468 | 0.46 |
| 16 | end_only | 0.468 | 0.468 | 0.468 | 1.00 |
| 32 | per_step | 0.231 | 0.088 ± 0.002 | 0.231 | 0.38 |
| 32 | end_only | 0.231 | 0.225 ± 0.007 | 0.230 | 0.97 |
- Per-step collapse onset (pi(OTHER|switch) >= 0.2): H=8 [725, 500, 525], H=16 [451, 1394, 1107],
  H=32 [300, 500, 350]. Final pi(OTHER|switch): ~0.70 at H=8, ~0.43 at H=16 and 32.
- Headline figure: `results/tf_success_vs_H.png`. Superseded: `results/tf_H8.*` (400 iterations).

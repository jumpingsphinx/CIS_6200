# CIS 6200 — synthetic track

Which process-verifier errors hurt RL training on long tasks? A toy state-tracking task with an exact
Bayes verifier, a tabular GRPO bench, and a 1.2M-parameter transformer trained with GRPO.

- **`HANDOFF.md`**: the task, learners, results and next steps. Start here.
- **`EXPERIMENTS.md`**: dated log of every experiment run, with where its files are.

## Layout

| path | contents |
|---|---|
| `task.py`, `verifiers.py` | task variants and exact forward filter; verifier family |
| `bench.py`, `run.py` | tabular GRPO learner and its sweeps (CPU) |
| `teacher.py`, `model.py`, `pretrain.py`, `grpo.py` | transformer: tokens, model, imitation pretraining, GRPO (GPU) |
| `pipeline.py`, `switch_test.py` | unattended transformer drivers (resumable) |
| `plots.py` | shared plotting |
| `analysis/` | diagnostics, theory overlay, slide figures (`python -m analysis.<name>`) |
| `tests/` | tests for every core module (`python -m tests`) |
| `results/<task>/` | results per task variant; `results/slides/` deck figures |
| `checkpoints/` | base models (not in git; rebuilt by `pipeline.py`) |

## Quick start

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
.venv/Scripts/python -m tests
```

Run everything from the repo root.

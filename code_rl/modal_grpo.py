"""Run GRPO jobs on Modal, one GPU container per run, all in parallel. Outputs go to the Modal Volume
`cis6200-grpo` (runs in /grpo/<name>/ plus /grpo/<name>.log, task pools in /pools, HF cache in /hf).

    modal setup                                                    # once: log in
    modal run --detach code_rl/modal_grpo.py --group smoke        # ~20 min, about $1: H = 16 memory + timing
    modal run --detach code_rl/modal_grpo.py --group all          # bg + h4_graph + sweep (15 runs)
    modal run --detach code_rl/modal_grpo.py --group bg           # or one group: matched-set cells b-g, H = 4
    modal run --detach code_rl/modal_grpo.py --group per_step     # two-account split: per_step on one,
    modal run --detach code_rl/modal_grpo.py --group end_only     #   end_only on the other
    modal run code_rl/modal_grpo.py --group all --dry             # print the runs, launch nothing
    modal run --detach code_rl/modal_grpo.py --group all --sample-runs # rerun grpo_sample on each adapter
                                                                     # (each run already samples itself at the end)
    modal volume get cis6200-grpo /grpo runs/modal                # pull results (git-ignored runs/)

--detach keeps the runs going when this laptop sleeps or the terminal closes: the laptop triggers one
CPU-only coordinator (`launch`), which starts every GPU run and waits for all of them. (A detached
`modal run` keeps only the last function the laptop triggered alive, so spawning the runs from the
laptop directly would lose all but one if it disconnected.) Watch with
`modal app logs cis6200-grpo` or the dashboard. A run that dies (preemption, crash) is retried and
resumes from its last saved adapter (grpo.resume_point). Launching a name that already finished
just re-reads it and exits; launching one that is still running starts a second writer: don't.

Task pools for H >= 16 are generated locally (code_rl/make_pools.sh, about 2 min) and uploaded from
runs/pools before launch, so no GPU sits idle generating them.
"""
import os
import shlex
import subprocess
import sys

import modal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
COMMON = f"--model {MODEL} --prompt v1 --iters 100"

# Per-H settings. Memory: Qwen3-4B's KV cache is ~144 KB per token in bf16; a sequence is prompt
# (~600 tokens at H = 16) plus completion (~35 tokens per step, up to 96 per step + 64). Logits for
# the update are seq x 152k vocab in float32, so micro shrinks with H. Hours are estimates from the
# measured H = 4 A100 run (43 s per iteration, 2 min per eval), scaled by sequence length.
HSET = {
    4:  dict(gpu="A100-40GB", hours=6,  args="--H 4 --micro 8 --eval-batch 32 --save-every 10"),
    8:  dict(gpu="A100-40GB", hours=10, args="--H 8 --micro 8 --eval-batch 32 --save-every 10"),
    16: dict(gpu="A100-80GB", hours=16, args="--H 16 --micro 4 --eval-batch 16 --save-every 5"),
}
# arm / credit -> (name part, args); floor_div is the blind primitive throughout
ARMS = {
    "oracle_ps": ("oracle_floordiv_ps", "--arm oracle --blind-prim floor_div --credit per_step"),
    "oracle_eo": ("oracle_floordiv_eo", "--arm oracle --blind-prim floor_div --credit end_only"),
    "wrong_ps": ("wrong_floordiv_ps", "--arm wrong --blind-prim floor_div --credit per_step"),
    "wrong_eo": ("wrong_floordiv_eo", "--arm wrong --blind-prim floor_div --credit end_only"),
    "flips_ps": ("flips23_floordiv_ps", "--arm flips --flip-rate 0.23 --blind-prim floor_div --credit per_step"),
    # outcome only: honest tests, every step credited by the final result (the last step's verdict)
    "oracle_ob": ("oracle_floordiv_ob", "--arm oracle --blind-prim floor_div --credit end_binary"),
    # floor_div exactly once, as the final step (--blind-pos last): no later verdict follows the blind step
    "last_oracle_ps": ("oracle_floordiv_last_ps", "--arm oracle --blind-prim floor_div --blind-pos last --credit per_step"),
    "last_wrong_eo": ("wrong_floordiv_last_eo", "--arm wrong --blind-prim floor_div --blind-pos last --credit end_only"),
    # the audit's fix: per-step credit, with the trusted end result at the steps of the operations the audit gated.
    # --flag-prims is the list in results/chain_outcome/H8_fresh_wrong_floor_div/gate.json, taken as it came;
    # the H = 16 audit (H16_fresh_wrong_floor_div/gate.json) returned the same list
    "wrong_ps_gate": ("wrong_floordiv_ps_gate",
                      "--arm wrong --blind-prim floor_div --credit per_step --flag-credit outcome --flag-prims floor_div"),
}


def spec(H, arm, suffix=""):
    part, a = ARMS[arm]
    return f"grpo_H{H}_{part}_q3_4b{suffix}", H, f"{a} {HSET[H]['args']}"


H4 = HSET[4]["args"]
GROUPS = {
    # matched-set cells b-g at H = 4, names as in grpo_colab.ipynb (cell a ran on Colab)
    "bg": [
        ("grpo_H4_wrong_floordiv_eo_q3_4b", 4, f"{ARMS['wrong_eo'][1]} {H4}"),
        ("grpo_H4_flips23_floordiv_ps_q3_4b", 4, f"{ARMS['flips_ps'][1]} {H4}"),
        ("grpo_H4_incomplete_chunksum_ps_q3_4b", 4, f"--arm incomplete --blind-prim chunk_sum --credit per_step {H4}"),
        ("grpo_H4_oracle_chunksum_ps_q3_4b", 4, f"--arm oracle --blind-prim chunk_sum --credit per_step {H4}"),
        ("grpo_H4_flips23_floordiv_eo_q3_4b", 4, f"--arm flips --flip-rate 0.23 --blind-prim floor_div --credit end_only {H4}"),
        ("grpo_H4_incomplete_chunksum_eo_q3_4b", 4, f"--arm incomplete --blind-prim chunk_sum --credit end_only {H4}"),
    ],
    "h4_graph": [spec(4, "oracle_eo")],     # wrong / per-step at H = 4 is the Mac pilot (MPS float32)
    # the toy's credit graph: blind / oracle under each credit, H = 8 / 16, one seed
    "sweep": [spec(H, a) for H in (8, 16) for a in ("oracle_ps", "oracle_eo", "wrong_ps", "wrong_eo")],
    "sweep_flips": [spec(H, "flips_ps") for H in (8, 16)],
    # two iterations at the largest H, evals included: checks H = 16 fits and times it
    "smoke": [("grpo_smoke_H16", 16, f"{ARMS['wrong_ps'][1]} {HSET[16]['args']} --iters 2 --eval-every 2")],
}
GROUPS["all"] = GROUPS["bg"] + GROUPS["h4_graph"] + GROUPS["sweep"]
# added 2026-12: outcome-only credit, and the blind step placed last (not part of "all")
GROUPS["outcome_smoke"] = [("grpo_smoke_H16_ob", 16, f"{ARMS['oracle_ob'][1]} {HSET[16]['args']} --iters 2 --eval-every 2")]
GROUPS["outcome_h16"] = [spec(16, "oracle_ob")]
GROUPS["outcome_h8"] = [spec(8, "oracle_ob")]
GROUPS["outcome_h4"] = [spec(4, "oracle_ob")]
GROUPS["outcome"] = [spec(H, "oracle_ob") for H in (4, 8, 16)]
GROUPS["last_smoke"] = [("grpo_smoke_H4_last_eo", 4, f"{ARMS['last_wrong_eo'][1]} {H4} --iters 2 --eval-every 2")]
GROUPS["last_eo"] = [spec(4, "last_wrong_eo")]
# the same run on a second seed (a seed also sets the task pools): only if the first one is unclear
GROUPS["last_eo_s1"] = [("grpo_H4_wrong_floordiv_last_eo_q3_4b_s1", 4, f"{ARMS['last_wrong_eo'][1]} {H4} --seed 1")]
GROUPS["last_ref"] = [spec(4, "last_oracle_ps")]
# wrong suite, per-step credit, gated by the fresh-task audit; same task pools as the H = 8 sweep
GROUPS["gated_h8"] = [spec(8, "wrong_ps_gate")]
# the same at H = 16, gated by the H = 16 fresh-task audit; same task pools as the H = 16 sweep
GROUPS["gated_h16"] = [spec(16, "wrong_ps_gate")]
# the Modal half of the work split across two accounts (cells b-g run on Colab): per-step on one,
# end-only on the other, about $55 each; together = h4_graph + sweep
GROUPS["per_step"] = [spec(H, a) for H in (8, 16) for a in ("oracle_ps", "wrong_ps")]
GROUPS["end_only"] = GROUPS["h4_graph"] + [spec(H, a) for H in (8, 16) for a in ("oracle_eo", "wrong_eo")]

vol = modal.Volume.from_name("cis6200-grpo", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("torch", "numpy", "transformers", "accelerate", "peft", "safetensors")
    .env({"HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PYTHONPATH": "/repo"})
    .add_local_dir(os.path.join(ROOT, "code_rl"), "/repo/code_rl",
                   ignore=["**/__pycache__", "**/*.ipynb"])
    .add_local_file(os.path.join(ROOT, "bench.py"), "/repo/bench.py")
    .add_local_file(os.path.join(ROOT, "task.py"), "/repo/task.py")
    .add_local_file(os.path.join(ROOT, "verifiers.py"), "/repo/verifiers.py")
)
app = modal.App("cis6200-grpo", image=image)


@app.function(volumes={"/vol": vol}, gpu="A100-40GB", cpu=4, memory=32768, timeout=24 * 3600,
              retries=modal.Retries(max_retries=2, initial_delay=30.0))
def train(name: str, args: str):
    """One run. The volume is committed right after each adapter save (the "[grpo] saved" line), when
    grpo is between iterations and the adapter folder is complete, so a retry resumes from it."""
    os.makedirs("/vol/grpo", exist_ok=True)
    out = f"/vol/grpo/{name}"
    cmd = [sys.executable, "-m", "code_rl.grpo", "--out", out, "--pool-dir", "/vol/pools",
           *shlex.split(COMMON), *shlex.split(args)]
    print(" ".join(cmd), flush=True)
    with open(f"{out}.log", "a") as log:
        p = subprocess.Popen(cmd, cwd="/repo", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            log.write(line); log.flush()
            print(line, end="", flush=True)
            if line.startswith("[grpo] saved adapter"):
                try:
                    vol.commit()
                except Exception as e:      # the next save commits again
                    print(f"[modal] commit failed: {e}", flush=True)
        p.wait()
    vol.commit()
    if p.returncode:
        raise RuntimeError(f"{name}: grpo exited {p.returncode}")
    if not name.startswith("grpo_smoke"):
        try:                    # a sampling failure must not retry (re-pay for) the finished run;
            _sample(name)       # rerun it alone with --sample-runs
        except Exception as e:
            print(f"[modal] sampling {name} failed: {e}", flush=True)
    return name


@app.function(volumes={"/vol": vol}, gpu="A100-40GB", cpu=4, memory=32768, timeout=3 * 3600)
def sample(name: str):
    """grpo_sample on a finished run (train already does this when a run ends; this reruns it)."""
    return _sample(name)


def _sample(name):
    """Blind-step kinds by stated reading and by position, trained and base; tables to
    /grpo/<name>.sample.txt, code to the run's blind_samples_*.jsonl."""
    out = f"/vol/grpo/{name}"
    r = subprocess.run([sys.executable, "-m", "code_rl.grpo_sample", "--out", out], cwd="/repo",
                       capture_output=True, text=True)
    with open(f"{out}.sample.txt", "w") as f:
        f.write(r.stdout + r.stderr[-4000:])
    vol.commit()
    print(r.stdout, flush=True)
    if r.returncode:
        raise RuntimeError(f"{name}: grpo_sample exited {r.returncode}\n{r.stderr[-2000:]}")
    return name


@app.function(cpu=0.25, memory=512, timeout=24 * 3600, nonpreemptible=True)
def launch(runs: list, sample_only: bool = False):
    """The one function the laptop triggers: starts every run's GPU container and waits for each, so
    the detached app stays alive until the last run ends. Not retried (a retry would start every run a
    second time); a failed run is reported, and the others keep going."""
    if sample_only:
        calls = [(n, sample.with_options(gpu=HSET[H]["gpu"]).spawn(n)) for n, H, _ in runs]
    else:
        calls = [(n, train.with_options(gpu=HSET[H]["gpu"], timeout=HSET[H]["hours"] * 3600).spawn(n, a))
                 for n, H, a in runs]
    print(f"[launch] started {len(calls)}: " + ", ".join(n for n, _ in calls), flush=True)
    report = []
    for n, c in calls:
        try:
            c.get()
            msg = f"done: {n}"
        except Exception as e:
            msg = f"FAILED: {n}: {e}"
        print(f"[launch] {msg}", flush=True)
        report.append(msg)
    return report


def needed_pools(runs):
    """(n, H, seed, prim, pos) of every pool these runs read, as grpo.run builds them."""
    from code_rl.grpo import parse_config
    out = set()
    for _, _, a in runs:
        c = parse_config(shlex.split(f"{COMMON} {a}"))
        prim = c.blind_prim if c.require_blind else None
        out |= {(c.n_train, c.H, c.seed, prim, c.blind_pos), (c.n_val, c.H, c.seed + 999_983, prim, c.blind_pos)}
    return out


@app.local_entrypoint()
def main(group: str = "bg", dry: bool = False, allow_generate: bool = False, sample_runs: bool = False):
    sys.path.insert(0, ROOT)
    from code_rl.grpo import pool_path
    runs = GROUPS[group]
    local = os.path.join(ROOT, "runs", "pools")
    missing = [p for p in needed_pools(runs) if p[1] >= 16 and not os.path.exists(pool_path(local, *p))]
    for name, H, a in runs:
        print(f"{name:45s} {HSET[H]['gpu']:10s} ~{HSET[H]['hours']:>2d} h max   {a}")
    if missing and not allow_generate:
        raise SystemExit(f"missing local pools {sorted(missing)}: run code_rl/make_pools.sh first, or pass "
                         "--allow-generate to build them on the GPU container")
    if dry:
        return
    if not sample_runs and os.path.isdir(local):
        with vol.batch_upload(force=True) as b:
            b.put_directory(local, "/pools")
        print(f"uploaded {local} -> /pools")
    print(f"starting the coordinator for {len(runs)} runs; with --detach, closing this terminal is safe")
    for line in launch.remote([list(r) for r in runs], sample_runs):
        print(line)

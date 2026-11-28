"""Run GRPO jobs on Modal, one GPU container per run, all in parallel. Outputs go to the Modal Volume
`cis6200-grpo` (runs in /grpo/<name>/ plus /grpo/<name>.log, task pools in /pools, HF cache in /hf).

    modal setup                                                    # once: log in
    modal run --detach code_rl/modal_grpo.py --group smoke        # ~25 min, about $1: H = 32 memory + timing
    modal run --detach code_rl/modal_grpo.py --group bg           # matched-set cells b-g, H = 4
    modal run --detach code_rl/modal_grpo.py --group sweep        # horizon sweep, H = 8 / 16 / 32
    modal run code_rl/modal_grpo.py --group sweep --dry           # print the runs, launch nothing
    modal volume get cis6200-grpo /grpo runs/modal                # pull results (git-ignored runs/)

--detach keeps the runs going when this laptop sleeps or the terminal closes. Watch with
`modal app logs cis6200-grpo` or the dashboard. A run that dies (preemption, crash) is retried and
resumes from its last saved adapter (grpo.resume_point). Launching a name that already finished
just re-reads it and exits; launching one that is still running starts a second writer: don't.

Task pools are generated locally (code_rl/make_pools.sh; H = 32 takes about an hour on the CPU) and
uploaded from runs/pools before launch, so no GPU sits idle generating them.
"""
import os
import shlex
import subprocess
import sys
import threading
import time

import modal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
COMMON = f"--model {MODEL} --prompt v1 --iters 100"

# Per-H settings. Memory: Qwen3-4B's KV cache is ~144 KB per token in bf16; a sequence is prompt
# (~1.1k tokens at H = 32) plus completion (~35 tokens per step, up to 96 per step + 64). Logits for
# the update are seq x 152k vocab in float32, so micro shrinks with H. Hours are estimates from the
# measured H = 4 A100 run (43 s per iteration, 2 min per eval), scaled by sequence length.
HSET = {
    4:  dict(gpu="A100-40GB", hours=6,  args="--H 4 --micro 8 --eval-batch 32 --save-every 10"),
    8:  dict(gpu="A100-40GB", hours=10, args="--H 8 --micro 8 --eval-batch 32 --save-every 10"),
    16: dict(gpu="A100-80GB", hours=16, args="--H 16 --micro 4 --eval-batch 16 --save-every 5"),
    32: dict(gpu="A100-80GB", hours=23, args="--H 32 --micro 2 --gen-batch 4 --eval-batch 8 "
                                             "--save-every 5 --eval-every 20 --n-train 800"),
}
# arm / credit -> (name part, args); floor_div is the blind primitive throughout
ARMS = {
    "oracle_ps": ("oracle_floordiv_ps", "--arm oracle --blind-prim floor_div --credit per_step"),
    "oracle_eo": ("oracle_floordiv_eo", "--arm oracle --blind-prim floor_div --credit end_only"),
    "wrong_ps": ("wrong_floordiv_ps", "--arm wrong --blind-prim floor_div --credit per_step"),
    "wrong_eo": ("wrong_floordiv_eo", "--arm wrong --blind-prim floor_div --credit end_only"),
    "flips_ps": ("flips23_floordiv_ps", "--arm flips --flip-rate 0.23 --blind-prim floor_div --credit per_step"),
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
    "h4_graph": [spec(4, "oracle_eo"), spec(4, "wrong_ps", "_cuda")],
    # the toy's credit graph: blind / oracle under each credit, H = 8 / 16 / 32, one seed
    "sweep": [spec(H, a) for H in (8, 16, 32) for a in ("oracle_ps", "oracle_eo", "wrong_ps", "wrong_eo")],
    "sweep_flips": [spec(H, "flips_ps") for H in (8, 16, 32)],
    # two iterations at the worst memory point, evals included: checks H = 32 fits and times it
    "smoke": [("grpo_smoke_H32", 32, f"{ARMS['wrong_ps'][1]} {HSET[32]['args']} --iters 2 --eval-every 2")],
}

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
    """One run; commits the volume every 2 min so a retry resumes from the latest adapter."""
    os.makedirs("/vol/grpo", exist_ok=True)
    out = f"/vol/grpo/{name}"
    cmd = [sys.executable, "-m", "code_rl.grpo", "--out", out, "--pool-dir", "/vol/pools",
           *shlex.split(COMMON), *shlex.split(args)]
    print(" ".join(cmd), flush=True)
    stop = threading.Event()

    def committer():
        while not stop.wait(120):
            try:
                vol.commit()
            except Exception as e:      # a failed commit is retried on the next tick
                print(f"[modal] commit failed: {e}", flush=True)

    threading.Thread(target=committer, daemon=True).start()
    with open(f"{out}.log", "a") as log:
        p = subprocess.Popen(cmd, cwd="/repo", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            log.write(line); log.flush()
            print(line, end="", flush=True)
        p.wait()
    stop.set()
    vol.commit()
    if p.returncode:
        raise RuntimeError(f"{name}: grpo exited {p.returncode}")
    return name


def needed_pools(runs):
    """(n, H, seed, prim) of every pool these runs read, as grpo.run builds them."""
    from code_rl.grpo import parse_config
    out = set()
    for _, _, a in runs:
        c = parse_config(shlex.split(f"{COMMON} {a}"))
        prim = c.blind_prim if c.require_blind else None
        out |= {(c.n_train, c.H, c.seed, prim), (c.n_val, c.H, c.seed + 999_983, prim)}
    return out


@app.local_entrypoint()
def main(group: str = "bg", dry: bool = False, allow_generate: bool = False):
    sys.path.insert(0, ROOT)
    from code_rl.grpo import pool_path
    runs = GROUPS[group]
    local = os.path.join(ROOT, "runs", "pools")
    missing = [p for p in needed_pools(runs) if p[1] >= 16 and not os.path.exists(pool_path(local, *p))]
    for name, H, a in runs:
        print(f"{name:45s} {HSET[H]['gpu']:10s} ~{HSET[H]['hours']:>2d} h max   {a}")
    if missing and not allow_generate:
        raise SystemExit(f"missing local pools {sorted(missing)}: run code_rl/make_pools.sh first, or pass "
                         "--allow-generate to build them on the GPU container (an idle hour at H = 32)")
    if dry:
        return
    if os.path.isdir(local):
        with vol.batch_upload(force=True) as b:
            b.put_directory(local, "/pools")
        print(f"uploaded {local} -> /pools")
    calls = [train.with_options(gpu=HSET[H]["gpu"], timeout=HSET[H]["hours"] * 3600).spawn(name, a)
             for name, H, a in runs]
    print(f"spawned {len(calls)} runs; waiting (Ctrl-C is safe with --detach)")
    for name in modal.FunctionCall.gather(*calls):
        print(f"done: {name}")

"""Outcome-based audit of a test suite on Modal (no training): base-model completions on fresh tasks
(code_rl.chain_audit), then flag and gate under each suite (code_rl.chain_outcome). One GPU container.
Outputs go to the Modal Volume `cis6200-grpo`: /audit/<folder>/ and /audit/<folder>.log.

    modal run code_rl/modal_audit.py --name fresh_h8 --dry            # print the commands, launch nothing
    modal run --detach code_rl/modal_audit.py --name smoke            # 8 tasks, a few minutes
    modal run --detach code_rl/modal_audit.py --name fresh_h8         # about an hour on an A100-40GB
    modal run --detach code_rl/modal_audit.py --name fresh_h16        # H = 16, on an A100-80GB
    modal volume get cis6200-grpo /audit runs/modal_audit             # pull results (git-ignored runs/)

The settings of an audit (horizon, tasks, seed, model, temperature) are fixed in AUDITS and committed before
it is run. Its task seed must be one that no training or validation pool draws from: grpo.make_pool reads
chain.make_tasks seeds s, s + 10007, s + 20014, ... for s = the run seed (training) and the run seed + 999983
(validation). Generation and scoring resume after a preemption: rollouts.jsonl and scored.jsonl are appended
per batch and the volume is committed after each.
"""
import os
import shlex
import subprocess
import sys

import modal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
# as the saved base data and the GRPO runs: T = 0.7, prompt v1, 16 completions per task
COMMON = f"--model {MODEL} --backend hf --temperature 0.7 --prompt v1 --k 16 --n-val 0"
BLIND = "floor_div"                 # defines the suites under audit; the audit reads it only for the answer key
SUITES = ("wrong", "complete")      # the suite a gated run trains under, and the control
AUDITS = {
    # name: (folder, args). --gen-batch 4 = 4 tasks x 16 completions per generate call
    "smoke": ("chain_smoke_H8", "--H 8 --n 8 --seed 500001 --gen-batch 4"),
    "fresh_h8": ("chain_H8_qwen3_4b2507_t07_s500000_n200", "--H 8 --n 200 --seed 500000 --gen-batch 4"),
    # the same audit at H = 16; none of its 200 tasks is in the H = 16 training or validation pool (checked)
    "fresh_h16": ("chain_H16_qwen3_4b2507_t07_s500000_n200", "--H 16 --n 200 --seed 500000 --gen-batch 4"),
}
# 64 sequences of up to ~2200 tokens at H = 16: the 80 GB card, as the H = 16 GRPO runs. Others: the default below
GPU = {"fresh_h16": "A100-80GB"}

vol = modal.Volume.from_name("cis6200-grpo", create_if_missing=True)
image = (           # the same layers as modal_grpo.py, so nothing is rebuilt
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
app = modal.App("cis6200-audit", image=image)


def commands(folder, args):
    """The audit's commands in order: generate and score, then flag and gate under each suite."""
    out = f"/vol/audit/{folder}"
    cmds = [["-m", "code_rl.chain_audit", "--out", out, *shlex.split(COMMON), *shlex.split(args)]]
    for suite in SUITES:
        for what in ("flag", "gate"):
            cmds.append(["-m", "code_rl.chain_outcome", what, "--out", out, "--suite", suite, "--blind-prim", BLIND])
    return cmds


@app.function(volumes={"/vol": vol}, gpu="A100-40GB", cpu=8, memory=32768, timeout=4 * 3600,
              retries=modal.Retries(max_retries=2, initial_delay=30.0))
def audit(folder: str, args: str):
    """One audit. Returns the gate tables as lines of text."""
    os.makedirs("/vol/audit", exist_ok=True)
    report = []
    with open(f"/vol/audit/{folder}.log", "a") as log:
        for cmd in commands(folder, args):
            line = " ".join(["python", *cmd])
            print(line, flush=True)
            log.write(line + "\n")
            p = subprocess.Popen([sys.executable, *cmd], cwd="/repo", stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True)
            keep = cmd[2] == "gate"
            if keep:
                report.append(f"== gate, {cmd[cmd.index('--suite') + 1]} suite")
            for line in p.stdout:
                log.write(line); log.flush()
                print(line, end="", flush=True)
                if keep:
                    report.append(line.rstrip())
                if line.startswith(("[generate]", "[score]")):      # a finished batch is on disk
                    try:
                        vol.commit()
                    except Exception as e:      # the next batch commits again
                        print(f"[modal] commit failed: {e}", flush=True)
            p.wait()
            if p.returncode:
                vol.commit()
                raise RuntimeError(f"{folder}: {' '.join(cmd[1:3])} exited {p.returncode}")
    vol.commit()
    return report


@app.local_entrypoint()
def main(name: str = "smoke", dry: bool = False):
    folder, args = AUDITS[name]
    for cmd in commands(folder, args):
        print(" ".join(["python", *cmd]))
    print(f"gpu: {GPU.get(name, 'A100-40GB')}")
    if dry:
        return
    print(f"starting audit {name}; with --detach, closing this terminal is safe")
    fn = audit.with_options(gpu=GPU[name]) if name in GPU else audit
    for line in fn.remote(folder, args):
        print(line)

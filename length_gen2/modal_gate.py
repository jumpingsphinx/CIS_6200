"""The gated runs of audit_gate.py on Modal (L4), all at once.

    .venv/bin/modal run length_gen2/modal_gate.py --smoke         # 3 iterations of one run
    .venv/bin/modal run --detach length_gen2/modal_gate.py        # the 800-iteration runs
    .venv/bin/modal volume get cis6200-length-gen2 audit_gate/runs <local dir>

Per-step credit with the steps audit.py locates credited by the final answer (--gate-steps), from the low-gate SFT
checkpoints. The lists are computed locally from results/audit and sent as flags. One-hour limit per run; a rerun
resumes from the last checkpoint. The runs these are compared with were trained on the Mac (MPS), these on CUDA.
"""
import os
import shlex
import subprocess
import sys

import modal

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
CKPTS = "length_gen2/results/recovery_lowgate/gate1/ckpts"

vol = modal.Volume.from_name("cis6200-length-gen2", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11").uv_pip_install("torch", "numpy")
         .env({"PYTHONUNBUFFERED": "1", "PYTHONPATH": "/repo"})
         .add_local_dir(os.path.join(REPO, "length_gen2"), "/repo/length_gen2",
                        ignore=["**/__pycache__", "**/*.pyc", "tests/**", "results/**", "**/*.pt", "**/.DS_Store", "*.md"])
         .add_local_file(os.path.join(REPO, CKPTS, "rep.pt"), "/ckpts/rep.pt")
         .add_local_file(os.path.join(REPO, CKPTS, "norep.pt"), "/ckpts/norep.pt"))
app = modal.App("cis6200-audit-gate", image=image)


@app.function(volumes={"/vol": vol}, gpu="L4", cpu=2, memory=8192, timeout=3600, max_containers=6)
def train(name: str, sft: str, flags: str, smoke: bool):
    out = f"/vol/audit_gate/{'smoke' if smoke else 'runs'}/{name}"
    os.makedirs(out, exist_ok=True)
    if os.path.exists(f"{out}/DONE"):
        print(f"[{name}] already complete, skipping", flush=True)
        return name
    cmd = [sys.executable, "-m", "length_gen2.grpo", "--ckpt", f"/ckpts/{sft}.pt", "--out", out, *shlex.split(flags)]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with open(f"{out}/log.txt", "a") as log:
        for line in p.stdout:
            log.write(line); log.flush()
            print(f"[{name}] {line}", end="", flush=True)
            if "saved checkpoint" in line:
                vol.commit()
    p.wait()
    vol.commit()
    if p.returncode:
        raise RuntimeError(f"{name} exited with {p.returncode}")
    return name


@app.local_entrypoint()
def main(smoke: bool = False):
    from length_gen2.audit_gate import jobs
    todo = jobs()[:1] if smoke else jobs()
    for name, _, flags, gated, steps in todo:
        print(f"{name}: gate {gated}, corrupted {steps}\n    {flags}")
    calls = [(name, train.spawn(name, sft, flags.replace("--iters 800", "--iters 3") if smoke else flags, smoke))
             for name, sft, flags, _, _ in todo]
    failed = 0
    for name, call in calls:
        try:
            call.get()
            print("done:", name, flush=True)
        except Exception as e:
            failed += 1
            print(f"FAILED: {name}: {e}", flush=True)
    if failed:
        raise SystemExit(1)

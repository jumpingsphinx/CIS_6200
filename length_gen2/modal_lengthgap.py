"""Chart E with a gap in the GRPO lengths: train on 2-6 and 10-16 swaps, test at 4, 8, 12, 16, 17, 18, 24 (Modal L4).

    .venv/bin/modal run length_gen2/modal_lengthgap.py --smoke                  # 3 iterations of the costliest run
    .venv/bin/modal run --detach length_gen2/modal_lengthgap.py                 # the four 800-iteration runs
    .venv/bin/modal volume get cis6200-length-gen2 lengthgap/runs <local dir>

Starts from the low-gate repair SFT (reasoning on 2-16 swaps). Corruption covers about the first quarter of the steps
(trigger "quarter"; steps 1-4 at 16 swaps). One-hour limit per run keeps the four runs near $4 at most; a rerun
resumes from the last checkpoint.
"""
import os
import shlex
import subprocess
import sys

import modal

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT = "length_gen2/results/recovery_lowgate/gate1/ckpts/rep.pt"
H_TRAIN, H_EVAL = (2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15, 16), (4, 8, 12, 16, 17, 18, 24)
BAD = "--defect wrong_target --at quarter"
RUNS = {"O": "--kind O --credit trajectory --lam 0",
        "P-T": "--kind S --credit trajectory --lam 1",
        "Q-T": f"--kind S --credit trajectory --lam 1 {BAD}",
        "Q-M": f"--kind S --credit per_step --lam 1 {BAD}"}

vol = modal.Volume.from_name("cis6200-length-gen2", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11").uv_pip_install("torch", "numpy")
         .env({"PYTHONUNBUFFERED": "1", "PYTHONPATH": "/repo"})
         .add_local_dir(os.path.join(REPO, "length_gen2"), "/repo/length_gen2",
                        ignore=["**/__pycache__", "**/*.pyc", "tests/**", "results/**", "**/*.pt", "**/.DS_Store", "*.md"])
         .add_local_file(os.path.join(REPO, CKPT), "/ckpts/rep.pt"))
app = modal.App("cis6200-lengthgap", image=image)


def command(tag, iters, out):
    return (f"--ckpt /ckpts/rep.pt --out {out} {RUNS[tag]} --sweep-run LG-gap-{tag} --seed 0 --iters {iters} "
            f"--H-train {' '.join(map(str, H_TRAIN))} --H-eval {' '.join(map(str, H_EVAL))} --probe-H 16 --eval-main-H 16 "
            "--G 16 --B 32 --eval-every 50 --eval-dense-every 10 --eval-dense-until 200")


@app.function(volumes={"/vol": vol}, gpu="L4", cpu=2, memory=8192, timeout=3600, max_containers=4)
def train(tag: str, iters: int):
    out = f"/vol/lengthgap/{'runs' if iters == 800 else 'smoke'}/rep_{tag}_r2-6_10-16_s0"
    os.makedirs(out, exist_ok=True)
    p = subprocess.Popen([sys.executable, "-m", "length_gen2.grpo", *shlex.split(command(tag, iters, out))],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with open(f"{out}/log.txt", "a") as log:
        for line in p.stdout:
            log.write(line); log.flush()
            print(f"[{tag}] {line}", end="", flush=True)
            if "saved checkpoint" in line:
                vol.commit()
    p.wait()
    vol.commit()
    if p.returncode:
        raise RuntimeError(f"{tag} exited with {p.returncode}")
    return tag


@app.local_entrypoint()
def main(smoke: bool = False):
    calls = [(t, train.spawn(t, 3 if smoke else 800)) for t in (["Q-M"] if smoke else RUNS)]
    failed = 0
    for tag, call in calls:
        try:
            call.get()
            print("done:", tag, flush=True)
        except Exception as e:
            failed += 1
            print(f"FAILED: {tag}: {e}", flush=True)
    if failed:
        raise SystemExit(1)

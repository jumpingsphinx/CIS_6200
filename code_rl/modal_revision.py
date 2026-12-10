"""Launch revision-coding GRPO groups on Modal (manifests: code_rl.revision_grpo.job_groups).

    modal run code_rl/modal_revision.py --group format_bench --dry     # print jobs, launch nothing
    modal run --detach code_rl/modal_revision.py --group format_bench  # parse rate / success before SFT decisions
    modal run --detach code_rl/modal_revision.py --group pilot
    modal volume get cis6200-revision /revision_v1 runs/revision_v1

The GPU worker holds the model and the HF cache but never executes model output: every snapshot runs in a
separate network-blocked Modal Sandbox (revision_runner.ModalSandboxRunner) with no secrets, no volumes and
no expected outputs. Verify that isolation (tests/test_revision_safety.py inside the sandbox image) before
the first live run.
"""
import os
import shlex
import subprocess
import sys

import modal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from code_rl.revision_grpo import job_groups  # noqa: E402

vol = modal.Volume.from_name("cis6200-revision", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("torch", "numpy", "transformers", "accelerate", "peft", "safetensors", "modal")
    .env({"HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": "/repo"})
    .add_local_dir(os.path.join(ROOT, "code_rl"), "/repo/code_rl", ignore=["**/__pycache__", "**/*.ipynb"])
    .add_local_file(os.path.join(ROOT, "bench.py"), "/repo/bench.py")        # imported by code_rl.grpo
    .add_local_file(os.path.join(ROOT, "task.py"), "/repo/task.py")
    .add_local_file(os.path.join(ROOT, "verifiers.py"), "/repo/verifiers.py")
)
app = modal.App("cis6200-revision", image=image)


@app.function(volumes={"/vol": vol}, gpu="A100-40GB", cpu=4, memory=32768, timeout=24 * 3600,
              retries=modal.Retries(max_retries=2, initial_delay=30.0))
def train(name: str, args: str):
    if os.path.exists(f"/vol/revision_v1/{name}/DONE"):
        return name
    cmd = [sys.executable, "-m", "code_rl.revision_grpo", *shlex.split(args)]
    print(" ".join(cmd), flush=True)
    os.makedirs("/vol/revision_v1", exist_ok=True)
    with open(f"/vol/revision_v1/{name}.log", "a") as log:
        p = subprocess.Popen(cmd, cwd="/repo", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
            if line.startswith("[grpo] saved adapter"):
                vol.commit()
        p.wait()
    if p.returncode == 0:
        open(f"/vol/revision_v1/{name}/DONE", "w").close()
    vol.commit()
    if p.returncode:
        raise RuntimeError(f"{name} exited {p.returncode}")
    return name


@app.function(cpu=0.25, memory=512, timeout=24 * 3600, nonpreemptible=True)
def launch(runs: list):
    calls = [(n, train.spawn(n, a)) for n, a in runs]
    report = []
    for n, c in calls:
        try:
            c.get()
            report.append(f"done: {n}")
        except Exception as e:
            report.append(f"FAILED: {n}: {e}")
    return report


@app.local_entrypoint()
def main(group: str = "format_bench", dry: bool = False):
    groups = job_groups()
    if group not in groups:
        raise SystemExit(f"unknown group {group!r}; choose from {sorted(groups)}")
    for n, a in groups[group]:
        print(f"  {n:28s} {a}")
    if not dry:
        for line in launch.remote(groups[group]):
            print(line)

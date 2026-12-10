"""Modal launcher for the isolated recovery sweep (NVIDIA L4, 24 GB).

    # Manifest only: no Modal app launch, GPU allocation, or image build:
    python -m length_gen2.jobs --group recovery_core

    # When ready to spend compute:
    modal run --detach length_gen2/modal_run.py --group recovery_core
    modal run --detach length_gen2/modal_run.py --group recovery_pilot
    modal run --detach length_gen2/modal_run.py --group recovery_full

The SFT gate must pass before launching dependent GRPO jobs. Outputs are stored on
the dedicated cis6200-length-gen2 volume under /vol/recovery_v2. The original
length_gen package and results are not uploaded or modified. Up to ten jobs run
concurrently (four by default); a rerun skips completed jobs and resumes GRPO.
"""
import os
import json
import shlex
import subprocess
import sys

import modal

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)          # `modal run length_gen2/modal_run.py` from any directory
from length_gen2.jobs import ROOT, build_groups, check, with_deps  # noqa: E402
vol = modal.Volume.from_name("cis6200-length-gen2", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("torch", "numpy", "matplotlib")
    .env({"PYTHONUNBUFFERED": "1", "PYTHONPATH": "/repo"})
    .add_local_dir(os.path.join(REPO, "length_gen2"), "/repo/length_gen2", ignore=["**/__pycache__", "**/*.pyc", "tests/**", "results/**", "**/*.pt", "**/.DS_Store", "*.md"])
)
app = modal.App("cis6200-recovery-v2", image=image)


def _output(args):
    argv = shlex.split(args)
    return os.path.join("/vol", argv[argv.index("--out") + 1])


def _sweep_sft(args):
    argv = shlex.split(args)
    return "--sweep" in argv and argv[argv.index("--sweep") + 1] == "1"


def _assert_gate(args):
    if not _sweep_sft(args):
        return
    audit_path = _output(args) + ".audit.json"
    if not os.path.isfile(audit_path):
        raise RuntimeError(f"Missing SFT gate audit: {audit_path}; do not launch GRPO")
    with open(audit_path) as f:
        audit = json.load(f)
    if not audit.get("gate", {}).get("pass"):
        raise RuntimeError(
            f"SFT gate failed: {audit_path}. Inspect it and improve SFT in a fresh run, "
            "rather than launching GRPO from the failed checkpoint."
        )


def _done(kind, args):
    out = _output(args)
    if kind == "sft":
        if not os.path.exists(out):
            return False
        _assert_gate(args)
        return True
    return os.path.exists(os.path.join(out, "DONE")) or ("--early-stop 1" in args and os.path.exists(os.path.join(out,"STOPPED.json")))


@app.function(volumes={"/vol": vol}, gpu="L4", cpu=2, memory=16384, timeout=6 * 3600, max_containers=10)
def run_job(kind: str, name: str, args: str):
    vol.reload()
    if _done(kind, args):
        print(f"[modal] {kind}/{name} already complete, skipping", flush=True)
        return name
    os.makedirs(f"/vol/{ROOT}/logs", exist_ok=True)
    cmd = [sys.executable, "-m", f"length_gen2.{'pretrain' if kind == 'sft' else 'grpo'}", *shlex.split(args)]
    print("[modal] " + " ".join(cmd), flush=True)
    with open(f"/vol/{ROOT}/logs/{name}.log", "a") as log:
        p = subprocess.Popen(cmd, cwd="/vol", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
            if "saved checkpoint" in line:
                vol.commit()
        p.wait()
    vol.commit()
    if p.returncode:
        raise RuntimeError(f"{kind}/{name} exited with {p.returncode}")
    if kind == "sft":
        _assert_gate(args)
    return name


@app.function(cpu=0.25, memory=512, timeout=24 * 3600, nonpreemptible=True)
def launch(jobs: list, parallel: int = 4):
    """Complete gates first; only launch jobs whose SFT dependencies succeeded."""
    report, succeeded = [], set()
    for phase in ("sft", "grpo"):
        selected = []
        for k, n, a, deps in jobs:
            if k != phase:
                continue
            if any(d not in succeeded for d in deps):
                report.append(f"BLOCKED: {k}/{n}: failed or missing SFT dependency")
            else:
                selected.append((k, n, a))
        for start in range(0, len(selected), parallel):
            calls = [(k, n, run_job.spawn(k, n, a)) for k, n, a in selected[start:start + parallel]]
            for k, n, call in calls:
                try:
                    call.get()
                    succeeded.add(n)
                    report.append(f"done: {k}/{n}")
                except Exception as e:
                    report.append(f"FAILED: {k}/{n}: {e}")
                print(f"[launch] {report[-1]}", flush=True)
    return report


@app.local_entrypoint()
def main(group: str = "recovery_core", dry: bool = False, parallel: int = 4, early_stop: bool = False):
    if not 1 <= parallel <= 10:
        raise SystemExit("--parallel must be between 1 and 10")
    groups = build_groups()
    check(groups)
    if group not in groups:
        raise SystemExit(f"unknown group {group!r}; choose from {sorted(groups)}")
    jobs = with_deps(groups[group], groups)
    if early_stop:
        jobs = [(k,n,a+" --early-stop 1" if k=="grpo" else a,d) for k,n,a,d in jobs]
    print(f"group {group}: {len(jobs)} jobs (max concurrent: {parallel})")
    for kind, name, args, deps in jobs:
        print(f"  [{kind}] {name}" + (f"  <- {', '.join(deps)}" if deps else "") + f"\n        {args}")
    if not dry:
        report = launch.remote([list(j) for j in jobs], parallel)
        for line in report:
            print(line)
        if any(line.startswith(("FAILED", "BLOCKED")) for line in report):
            raise SystemExit("One or more jobs failed or were blocked. Inspect the SFT audit and logs.")

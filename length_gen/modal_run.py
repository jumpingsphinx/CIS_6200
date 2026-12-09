"""Launch recovery_v1 job groups on Modal (manifests in length_gen/jobs.py).

    python -m length_gen.jobs --group pilot                            # dry run without Modal
    modal run length_gen/modal_run.py --group pilot --dry              # same, through Modal's CLI
    modal run --detach length_gen/modal_run.py --group smoke           # tiny end-to-end check
    modal run --detach length_gen/modal_run.py --group sft_gate        # gate: read audits before RL
    modal run --detach length_gen/modal_run.py --group pilot
    modal run --detach length_gen/modal_run.py --group matched_controls
    modal run --detach length_gen/modal_run.py --group main_sft        # then --group main
    modal volume get cis6200-length-gen /recovery_v1 runs/recovery_v1  # pull results

Outputs live under /vol/recovery_v1/{ckpts,runs} on the existing `cis6200-length-gen` volume, beside
(never over) earlier experiments. An SFT job whose checkpoint exists and a GRPO job with a DONE file
are skipped; an unfinished GRPO run resumes from ckpt_latest.pt. A CPU coordinator runs the group's
missing SFT checkpoints first, then all GRPO jobs in parallel, so --detach survives a closed laptop.
"""
import os
import shlex
import subprocess
import sys

import modal

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)          # `modal run length_gen/modal_run.py` from any directory
from length_gen.jobs import ROOT, build_groups, check, with_deps  # noqa: E402
vol = modal.Volume.from_name("cis6200-length-gen", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("torch", "numpy", "matplotlib")
    .env({"PYTHONUNBUFFERED": "1", "PYTHONPATH": "/repo"})
    .add_local_dir(os.path.join(REPO, "length_gen"), "/repo/length_gen", ignore=["**/__pycache__", "tests/**", "*.md"])
)
app = modal.App("cis6200-recovery-v1", image=image)


def _done(kind, args):
    out = os.path.join("/vol", args.split("--out ")[1].split()[0])
    return os.path.exists(out) if kind == "sft" else os.path.exists(os.path.join(out, "DONE"))


@app.function(volumes={"/vol": vol}, gpu="L4", cpu=2, memory=16384, timeout=6 * 3600,
              retries=modal.Retries(max_retries=2, initial_delay=20.0))
def run_job(kind: str, name: str, args: str):
    vol.reload()
    if _done(kind, args):
        print(f"[modal] {kind}/{name} already complete, skipping", flush=True)
        return name
    os.makedirs(f"/vol/{ROOT}/logs", exist_ok=True)
    cmd = [sys.executable, "-m", f"length_gen.{'pretrain' if kind == 'sft' else 'grpo'}", *shlex.split(args)]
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
    return name


@app.function(cpu=0.25, memory=512, timeout=24 * 3600, nonpreemptible=True)
def launch(jobs: list):
    report = []
    for phase in ("sft", "grpo"):          # every GRPO job depends only on SFT checkpoints
        calls = [(f"{k}/{n}", run_job.spawn(k, n, a)) for k, n, a, _ in jobs if k == phase]
        for label, call in calls:
            try:
                call.get()
                report.append(f"done: {label}")
            except Exception as e:
                report.append(f"FAILED: {label}: {e}")
            print(f"[launch] {report[-1]}", flush=True)
    return report


@app.local_entrypoint()
def main(group: str = "pilot", dry: bool = False):
    groups = build_groups()
    check(groups)
    if group not in groups:
        raise SystemExit(f"unknown group {group!r}; choose from {sorted(groups)}")
    jobs = with_deps(groups[group], groups)
    print(f"group {group}: {len(jobs)} jobs")
    for kind, name, args, deps in jobs:
        print(f"  [{kind}] {name}" + (f" <- {', '.join(deps)}" if deps else "") + f"\n        {args}")
    if not dry:
        for line in launch.remote([list(j) for j in jobs]):
            print(line)

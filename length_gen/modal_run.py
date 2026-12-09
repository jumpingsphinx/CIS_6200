"""Run length_gen SFT and GRPO jobs on Modal, one GPU container per run, in parallel.

Outputs go to the isolated Modal Volume `cis6200-length-gen`:
  - /vol/ckpts/<name>.pt          pretrained SFT base checkpoints
  - /vol/runs/<name>/             GRPO history.jsonl, ckpt_latest.pt, final.pt, DONE
  - /vol/runs/<name>.log          stdout/stderr log

Usage:
    modal setup                                                          # once: log in
    modal run length_gen/modal_run.py --group sft_gate --dry             # inspect jobs
    modal run --detach length_gen/modal_run.py --group smoke             # ~2 min sanity test
    modal run --detach length_gen/modal_run.py --group sft_gate          # Stage 0: SFT length-gen gate
    modal run --detach length_gen/modal_run.py --group s4_placement      # Stage 1: first_half vs second_half
    modal run --detach length_gen/modal_run.py --group s5_grid           # Stage 2: S_5 FPR x FNR grid
    modal volume get cis6200-length-gen /runs runs/length_gen            # pull results locally
    modal volume get cis6200-length-gen /ckpts runs/length_gen/ckpts     # pull checkpoints locally

Like code_rl/modal_grpo.py, `--detach` launches a remote CPU coordinator (`launch`) that spawns
all GPU containers and waits for them so closing your laptop never interrupts the sweep.
"""
import os
import shlex
import subprocess
import sys

import modal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Stage 0: SFT base checkpoints (test plain RoPE, RoPE + position jitter, and pointer-tag fallback)
SFT_SPECS = {
    "s4_markov": "--n-items 4 --teacher-mode markov --steps 4000 --d-model 128 --n-head 4 --d-mlp 512",
    "s4_mixed": "--n-items 4 --teacher-mode mixed --steps 4000 --d-model 128 --n-head 4 --d-mlp 512",
    "s4_mixed_jitter": "--n-items 4 --teacher-mode mixed --steps 4000 --pos-jitter-max 128 --d-model 128 --n-head 4 --d-mlp 512",
    "s4_mixed_ptrs": "--n-items 4 --n-ptrs 16 --teacher-mode mixed --steps 4000 --d-model 128 --n-head 4 --d-mlp 512",
    "s5_markov": "--n-items 5 --teacher-mode markov --steps 6000 --d-model 192 --n-head 6 --d-mlp 768",
    "s5_mixed": "--n-items 5 --teacher-mode mixed --steps 6000 --d-model 192 --n-head 6 --d-mlp 768",
    "s5_mixed_jitter": "--n-items 5 --teacher-mode mixed --steps 6000 --pos-jitter-max 128 --d-model 192 --n-head 6 --d-mlp 768",
}


def _sft_job(name: str, extra: str = ""):
    args = f"{SFT_SPECS[name]} {extra}".strip()
    return ("sft", name, f"--out /vol/ckpts/{name}.pt {args}")


def _grpo_job(name: str, ckpt_name: str, args: str):
    return ("grpo", name, f"--ckpt /vol/ckpts/{ckpt_name}.pt --out /vol/runs/{name} {args}")


def build_groups(s4_ckpt: str = "s4_mixed", s5_ckpt: str = "s5_mixed") -> dict[str, list]:
    groups = {}

    # Ultra-fast smoke test (~2 min on L4/T4)
    groups["smoke"] = [
        ("sft", "smoke_s4", "--n-items 4 --teacher-mode mixed --steps 300 --log-every 100 --n-audit 64 --H-eval 8 16 32 --out /vol/ckpts/smoke_s4.pt"),
        ("grpo", "smoke_grpo", "--ckpt /vol/ckpts/smoke_s4.pt --out /vol/runs/smoke_grpo --regime blind_spot --placement first_half --credit rtg --iters 40 --eval-every 20 --save-every 40 --n-eval 64 --H-eval 8 16 32"),
    ]

    # Stage 0: SFT length-generalization gate
    groups["sft_gate"] = [
        _sft_job("s4_markov"),
        _sft_job("s4_mixed"),
        _sft_job("s4_mixed_jitter"),
        _sft_job("s4_mixed_ptrs"),
        _sft_job("s5_markov"),
        _sft_job("s5_mixed"),
        _sft_job("s5_mixed_jitter"),
    ]

    # Stage 1: Core placement (first_half vs second_half) x verifier regime x credit on S_4
    s4_runs = []
    credits = ("per_step", "rtg", "end_only")
    regimes_by_placement = [
        ("uniform", "oracle", ""),
        ("first_half", "missing", ""),
        ("second_half", "missing", ""),
        ("first_half", "sound_incomplete", "--fnr 0.5"),
        ("second_half", "sound_incomplete", "--fnr 0.5"),
        ("first_half", "complete_unsound", "--fpr 1.0"),
        ("second_half", "complete_unsound", "--fpr 1.0"),
        ("first_half", "blind_spot", "--rate 1.0"),
        ("second_half", "blind_spot", "--rate 1.0"),
        ("uniform", "random_flip", "--flip-rate 0.25"),
    ]
    for seed in (0, 1):
        for credit in credits:
            for placement, regime, rargs in regimes_by_placement:
                rname = f"s4_{placement}_{regime}_{credit}_s{seed}"
                cmd_args = (
                    f"--regime {regime} --placement {placement} {rargs} "
                    f"--credit {credit} --iters 800 --eval-every 50 --save-every 200 --seed {seed}"
                ).strip()
                s4_runs.append(_grpo_job(rname, s4_ckpt, cmd_args))
    groups["s4_placement"] = s4_runs

    # Stage 2a: S_5 flagship 2D Soundness (FPR) x Completeness (FNR) heatmap grid (48 runs)
    s5_grid = []
    for credit in ("per_step", "rtg", "end_only"):
        for fpr in (0.0, 0.25, 0.5, 1.0):
            for fnr in (0.0, 0.25, 0.5, 1.0):
                if fpr == 0.0 and fnr == 0.0:
                    rname = f"s5_grid_oracle_{credit}_s0"
                    cmd_args = f"--regime oracle --placement first_half --credit {credit} --iters 1000 --eval-every 50 --save-every 250 --seed 0"
                else:
                    rname = f"s5_grid_fpr{int(fpr*100)}_fnr{int(fnr*100)}_{credit}_s0"
                    cmd_args = (
                        f"--regime grid_2d --placement first_half --fpr {fpr} --fnr {fnr} "
                        f"--credit {credit} --iters 1000 --eval-every 50 --save-every 250 --seed 0"
                    )
                s5_grid.append(_grpo_job(rname, s5_ckpt, cmd_args))
    groups["s5_grid"] = s5_grid

    # Stage 2b: S_5 support ablation (SFT-Markov vs SFT-Mixed) across placements (72 runs)
    s5_ablation = []
    for base_ckpt, tag in (("s5_markov", "mkv"), (s5_ckpt, "mix")):
        for placement in ("first_half", "second_half", "swap"):
            for regime, rargs in (("sound_incomplete", "--fnr 0.5"), ("complete_unsound", "--fpr 1.0"), ("blind_spot", "--rate 1.0")):
                for credit in ("per_step", "rtg"):
                    for seed in (0, 1):
                        rname = f"s5_{tag}_{placement}_{regime}_{credit}_s{seed}"
                        cmd_args = (
                            f"--regime {regime} --placement {placement} {rargs} "
                            f"--credit {credit} --iters 1000 --eval-every 50 --save-every 250 --seed {seed}"
                        )
                        s5_ablation.append(_grpo_job(rname, base_ckpt, cmd_args))
    groups["s5_ablation"] = s5_ablation
    return groups


vol = modal.Volume.from_name("cis6200-length-gen", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("torch", "numpy", "matplotlib")
    .env({"PYTHONUNBUFFERED": "1", "PYTHONPATH": "/repo"})
    .add_local_dir(os.path.join(ROOT, "length_gen"), "/repo/length_gen", ignore=["**/__pycache__"])
)
app = modal.App("cis6200-length-gen", image=image)


@app.function(
    volumes={"/vol": vol},
    gpu="L4",
    cpu=2,
    memory=16384,
    timeout=4 * 3600,
    retries=modal.Retries(max_retries=2, initial_delay=20.0),
)
def run_job(kind: str, name: str, args: str):
    os.makedirs("/vol/ckpts", exist_ok=True)
    os.makedirs("/vol/runs", exist_ok=True)

    if kind == "sft":
        ckpt_file = f"/vol/ckpts/{name}.pt"
        if os.path.exists(ckpt_file):
            print(f"[modal] sft checkpoint exists, skipping: {ckpt_file}", flush=True)
            return name
        mod = "length_gen.pretrain"
        log_path = f"/vol/ckpts/{name}.log"
    elif kind == "grpo":
        done_file = f"/vol/runs/{name}/DONE"
        if os.path.exists(done_file):
            print(f"[modal] grpo run already DONE, skipping: {name}", flush=True)
            return name
        mod = "length_gen.grpo"
        log_path = f"/vol/runs/{name}.log"
    else:
        raise ValueError(kind)

    cmd = [sys.executable, "-m", mod, *shlex.split(args)]
    print("[modal] " + " ".join(cmd), flush=True)
    with open(log_path, "a") as log:
        p = subprocess.Popen(cmd, cwd="/repo", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
            if line.startswith("[grpo] saved checkpoint") or line.startswith("[pretrain] saved checkpoint"):
                try:
                    vol.commit()
                except Exception as e:
                    print(f"[modal] commit warning: {e}", flush=True)
        p.wait()
    vol.commit()
    if p.returncode != 0:
        raise RuntimeError(f"{kind}/{name} exited with code {p.returncode}")
    return name


@app.function(cpu=0.25, memory=512, timeout=12 * 3600, nonpreemptible=True)
def launch(jobs: list, gpu: str = "L4", sequential_smoke: bool = False):
    """Remote coordinator: spawns all jobs in parallel (or sequentially for smoke) and waits."""
    report = []
    if sequential_smoke:
        for kind, name, args in jobs:
            try:
                run_job.with_options(gpu=gpu).remote(kind, name, args)
                msg = f"done: {kind}/{name}"
            except Exception as e:
                msg = f"FAILED: {kind}/{name}: {e}"
            print(f"[launch] {msg}", flush=True)
            report.append(msg)
        return report

    calls = [(f"{kind}/{name}", run_job.with_options(gpu=gpu).spawn(kind, name, args)) for kind, name, args in jobs]
    print(f"[launch] spawned {len(calls)} jobs on {gpu}", flush=True)
    for label, call in calls:
        try:
            call.get()
            msg = f"done: {label}"
        except Exception as e:
            msg = f"FAILED: {label}: {e}"
        print(f"[launch] {msg}", flush=True)
        report.append(msg)
    return report


@app.local_entrypoint()
def main(
    group: str = "sft_gate",
    gpu: str = "L4",
    s4_ckpt: str = "s4_mixed",
    s5_ckpt: str = "s5_mixed",
    dry: bool = False,
):
    groups = build_groups(s4_ckpt=s4_ckpt, s5_ckpt=s5_ckpt)
    if group not in groups:
        raise SystemExit(f"Unknown group {group!r}; choose from {sorted(groups)}")
    jobs = groups[group]
    print(f"Group {group!r}: {len(jobs)} jobs on {gpu}")
    for kind, name, args in jobs:
        print(f"  [{kind:4s}] {name:46s} {args}")
    if dry:
        return
    print(f"Starting remote coordinator for {len(jobs)} jobs (with --detach, closing this terminal is safe)")
    for line in launch.remote([list(j) for j in jobs], gpu=gpu, sequential_smoke=(group == "smoke")):
        print(line)

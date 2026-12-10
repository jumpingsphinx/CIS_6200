"""Run a job group from length_gen2/jobs.py on this machine, one job at a time (CUDA, else Mac GPU, else CPU).

    python -m length_gen2.local_run --group all_inits --dry     # list what would run
    caffeinate -i python -m length_gen2.local_run --group all_inits

Outputs go to <root>/recovery_v2/{ckpts,runs,logs} (root defaults to length_gen2/results/). A job
is skipped when its output is complete (SFT checkpoint exists / GRPO DONE file exists), and an
unfinished GRPO run resumes from its ckpt_latest.pt, so rerunning the same command continues where it
stopped. Each GRPO job's SFT checkpoint is trained just before it is first needed. Stops at the first
failure and prints the end of that job's log.
"""
import argparse
import os
import shlex
import subprocess
import sys
import time

from length_gen2.jobs import ROOT, _parse_sft_name, build_groups, check, sft

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def localize(args, root):
    return args.replace(f" {ROOT}/", f" {root}/{ROOT}/")


def out_path(args):
    return os.path.join(REPO, args.split("--out ")[1].split()[0])


def is_done(kind, args):
    out = out_path(args)
    return os.path.exists(out) if kind == "sft" else os.path.exists(os.path.join(out, "DONE"))


def ordered(jobs, groups):
    """The group's jobs, each GRPO job preceded by its SFT checkpoint job the first time it is needed."""
    all_sft = {j[1]: j for js in groups.values() for j in js if j[0] == "sft"}
    seen, out = set(), []
    for job in jobs:
        for d in job[3]:
            if d not in seen:
                seen.add(d)
                out.append(all_sft.get(d) or sft(*_parse_sft_name(d)))
        if job[1] not in seen:
            seen.add(job[1])
            out.append(job)
    return out


def run(kind, name, args, log_dir):
    cmd = [sys.executable, "-m", f"length_gen2.{'pretrain' if kind == 'sft' else 'grpo'}", *shlex.split(args)]
    log_path = os.path.join(log_dir, f"{name}.log")
    with open(log_path, "a") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        log.flush()
        code = subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT).returncode
    if code:
        with open(log_path) as f:
            tail = f.readlines()[-20:]
        sys.exit(f"[local] FAILED {kind}/{name} (exit {code}); end of {log_path}:\n" + "".join(tail))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    groups = build_groups()
    ap.add_argument("--group", choices=sorted(groups), required=True)
    ap.add_argument("--root", default="length_gen2/results", help="directory (relative to the repo) that holds recovery_v2/")
    ap.add_argument("--dry", action="store_true", help="list the jobs and whether each is already done")
    ap.add_argument("--require-mps", action="store_true", help="refuse to run unless the Mac GPU is available")
    a = ap.parse_args(argv)
    if a.require_mps:
        import torch
        if torch.cuda.is_available() or not torch.backends.mps.is_available():
            sys.exit("[local] --require-mps: Mac GPU (MPS) not available")
    check(groups)
    jobs = [(k, n, localize(args, a.root), d) for k, n, args, d in ordered(groups[a.group], groups)]
    log_dir = os.path.join(REPO, a.root, ROOT, "logs")
    os.makedirs(log_dir, exist_ok=True)
    todo = [j for j in jobs if not is_done(j[0], j[2])]
    print(f"[local] group {a.group}: {len(jobs)} jobs, {len(jobs) - len(todo)} already done", flush=True)
    t0 = time.time()
    for i, (kind, name, args, _) in enumerate(jobs, 1):
        if is_done(kind, args):
            print(f"[local] {i}/{len(jobs)} {kind}/{name}: done, skipping", flush=True)
            continue
        if a.dry:
            print(f"[local] {i}/{len(jobs)} {kind}/{name}: would run\n        {args}", flush=True)
            continue
        t = time.time()
        print(f"[local] {i}/{len(jobs)} {kind}/{name} ... ", end="", flush=True)
        run(kind, name, args, log_dir)
        print(f"{time.time() - t:.0f}s (total {(time.time() - t0) / 60:.1f} min)", flush=True)
    if not a.dry:
        print(f"[local] group {a.group} complete; outputs in {os.path.join(a.root, ROOT)}", flush=True)


if __name__ == "__main__":
    main()

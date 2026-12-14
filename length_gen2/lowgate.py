"""Queue for the low-success 16-swap experiments: results/recovery_lowgate/{gate1,gate2}/{ckpts,runs,logs}.

    python -m length_gen2.lowgate --dry                 # print every job
    caffeinate -i python -m length_gen2.lowgate core    # gate-1 SFT, outcome-only vs clean per-step / trajectory, one
                                                        # retweaked gate if outcome-only learns fastest, then the core
                                                        # runs (charts A, E, F, K, figure 2), all for 400 iterations
    caffeinate -i python -m length_gen2.lowgate verifiers  # chart I (all verifier types), 400 iterations
    caffeinate -i python -m length_gen2.lowgate extend  # resume the core and verifier runs to 800 iterations
    caffeinate -i python -m length_gen2.lowgate chartI  # the five lines of pres_figs chart I to 1600 iterations, continued
                                                        # from copies of the 800-iteration runs (rep_*_i1600_s0)
    caffeinate -i python -m length_gen2.lowgate chartK  # the seven lines of pres_figs chart K to 1600, the same way
    caffeinate -i python -m length_gen2.lowgate kdose   # chart K: trajectory credit with steps 1-8, 1-10, 1-12 corrupted
    caffeinate -i python -m length_gen2.lowgate klast   # chart K: steps 13-16 corrupted, the final step included
    caffeinate -i python -m length_gen2.lowgate norepK  # chart K without the repair SFT: steps 1-8, 1-10, 1-12, 1-15 trajectory, to 1600
    caffeinate -i python -m length_gen2.lowgate audit   # runs the audit chart (audit.py) still needs: blind swaps, both SFTs
    caffeinate -i python -m length_gen2.lowgate extras  # everything else (seeds, charts B, C, H, J, M)

Resumable: finished jobs are skipped. Evaluation is every 10 iterations up to 200, then every 50.

GRPO is on 16 swaps (the 6-12 range of charts C and E becomes 12-24). Corrupted steps follow figure 2: early = 1-4,
late = 12-15, random = four non-final steps redrawn for every problem; step 16 is never corrupted, except in klast. Experiments that
had steps 1-3 corrupted use the early placement.
"""
import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2, ROOT = "length_gen2/results/recovery_v2", "length_gen2/results/recovery_lowgate"
DENSE = "--eval-every 50 --eval-dense-every 10 --eval-dense-until 200"
COMMON = f"--probe-H 16 --eval-main-H 16 --G 16 --B 32 {DENSE}"
# gate 2 lowers per-step success, the lever that set how much outcome-only lagged in earlier SFTs
# (`primary`: 41% per step, 1% rollout success, outcome-only slowest), and keeps the repair window.
GATES = {"gate1": "--p-follow 0.70 --step-target 0.70 --final-min 0.02 --final-max 0.10",
         "gate2": "--p-follow 0.55 --step-target 0.55 --final-min 0.005 --final-max 0.05"}
# demos repair 70% of mistakes: at 42% the sampled repair rate levelled off near 28%, below the gate
REP = "--p-recover 0.70 --repair-min 0.35 --repair-max 0.50"
NOREP = "--p-recover 0.0 --repair-min 0.0 --repair-max 0.05 --final-min 0.0"


EARLY, LATE, RAND = (1, 2, 3, 4), (12, 13, 14, 15), "random"


def S(steps=(), credit="per_step", lam=1, kind="S", extra=""):
    where = "random4" if steps == RAND else f"fixed --corrupt-steps {' '.join(map(str, steps))}"
    bad = f" --defect wrong_target --at {where}" if steps else ""
    return f"--kind {kind} --credit {credit} --lam {lam}{bad} {extra}".strip()


O, T = "--kind O --credit trajectory --lam 0", "trajectory"
INJ = "--inject-frac 0.25 --inject-error"
GM = S(EARLY, lam=.5, extra="--graded 1")


def run(tag, flags, sft="rep", seed=0, iters=800, rng=""):
    H = {"": "16", "r12-24": " ".join(map(str, range(12, 25)))}[rng]
    evals = "16 24 32" if rng else "8 16 24 32"
    name = "_".join(x for x in (sft, tag, f"i{iters}" if iters != 800 else "", rng, f"s{seed}") if x)
    return name, sft, f"{flags} --sweep-run LG-{tag} --seed {seed} --iters {iters} --H-train {H} --H-eval {evals} {COMMON}"


DECISION = [run("O", O), run("P-M", S()), run("P-T", S(credit=T))]
CORE = DECISION + [
    # charts A and K, and figure 2 with the repair SFT
    run("E4-M", S(EARLY)), run("R4-M", S(RAND)), run("L4-M", S(LATE)),
    run("E4-T", S(EARLY, T)), run("R4-T", S(RAND, T)), run("L4-T", S(LATE, T)),
    # figure 2 without repair (also chart D)
    run("P-M", S(), "norep"), run("O", O, "norep"),
    *[run(f"{n}4-{c}", S(st, cr), "norep") for c, cr in (("M", "per_step"), ("T", T))
      for n, st in (("E", EARLY), ("R", RAND), ("L", LATE))],
    # chart E (12-24 swaps)
    *[run(t, f, rng="r12-24") for t, f in (("O", O), ("E4-M", S(EARLY)), ("E4-T", S(EARLY, T)))],
]
# chart I: every verifier type, steps 1-4 corrupted, per-step credit
VERIFIERS = [
    run("L-E4-M", S(EARLY, kind="L")),
    *[run(f"W{k}-E4-M", S(EARLY, kind="W", extra=f"--k {k}")) for k in (2, 3, 4)],
    *[run(f"M{m}2-E4-M", S(EARLY, kind="M", extra=f"--k 2 --mix {m}")) for m in ("S", "L", "SL", "SW", "SLW")],
    *[run(f"M{m}2-E4-M-mix", S(EARLY, lam=.5, kind="M", extra=f"--k 2 --mix {m}")) for m in ("SW", "SLW")],
]
CHART_I = [(t, f) for t, f in (("O", O), ("E4-M", S(EARLY)), ("L-E4-M", S(EARLY, kind="L")),
                               *[(f"W{k}-E4-M", S(EARLY, kind="W", extra=f"--k {k}")) for k in (2, 3)])]
# pres_figs chart K to 1600 (its steps 1-4 per-step line is shared with chart I)
CHART_K = [(t, f) for t, f in (("P-M", S()), ("E4-M", S(EARLY)), ("E4-T", S(EARLY, T)), ("R4-M", S(RAND)), ("R4-T", S(RAND, T)),
                               ("L4-M", S(LATE)), ("L4-T", S(LATE, T)))]
# chart K: how many corrupted steps trajectory credit survives (steps 1-k of 16)
K_DOSE = [run(f"E{k}-T", S(tuple(range(1, k + 1)), T), iters=1600) for k in (8, 10, 12)]
# chart K: the last four steps corrupted, the final one included (so no clean step follows)
K_LAST = [run(f"F4-{c}", S((13, 14, 15, 16), cr).replace("--at fixed ", "--at fixed_last "), iters=1600)
          for c, cr in (("M", "per_step"), ("T", T))]
# chart K without the repair SFT: trajectory credit with steps 1-8, 1-10, 1-12, 1-15 corrupted, from norep.pt. Its other
# lines (and steps 1-4) are the 800-iteration norep runs of CORE; the steps 1-4 trajectory run is continued to 1600.
K_DOSE_NOREP = [run(f"E{k}-T", S(tuple(range(1, k + 1)), T), "norep", iters=1600) for k in (8, 10, 12, 15)]
# audit chart: S verifier that scores swap 1-2 (B1), or 1-2, 2-3 and 3-4 (B3), as another swap wherever it occurs before
# the last step; then the no-repair runs that the other rows still lack
BLIND = {"B1": "0", "B3": "0 4 7"}
AUDIT = [run(f"{b}-{c}", f"{S(credit=cr)} --defect wrong_target --at ops --blind-ops {ops}", sft)
         for sft in ("rep", "norep") for b, ops in BLIND.items() for c, cr in (("M", "per_step"), ("T", T))]
AUDIT += [run("P-T", S(credit=T), "norep"), *[run(f"F4-{c}", S((13, 14, 15, 16), cr).replace("--at fixed ", "--at fixed_last "), "norep")
                                             for c, cr in (("M", "per_step"), ("T", T))]]
EXTRAS = [
    run("O", O, seed=1), run("O", O, seed=2),
    *[run("E4-M-graded-mix", GM, seed=s) for s in (0, 1, 2)], run("E4-T-mix", S(EARLY, T, .5)),
    # chart C
    *[run(t, f, rng="r12-24") for t, f in (("P-T", S(credit=T)), ("E4-M-graded-mix", GM))],
    # chart B
    run("E4-M-graded", S(EARLY, extra="--graded 1")), run("E4-M-mix", S(EARLY, lam=.5)),
    # chart M
    run("O-injsub", f"{O} {INJ} substitute"), run("O-injrand", f"{O} {INJ} random"),
    run("P-T-injrand", S(credit=T, extra=f"{INJ} random")), run("E4-M-injrand", S(EARLY, extra=f"{INJ} random")),
    # chart H (its plain W2 run is in VERIFIERS)
    *[run(f"W2-E4-M{n}", S(EARLY, lam=l, kind="W", extra=f"--k 2{x}")) for n, l, x in
      (("-mix", .5, ""), ("-graded-mix", .5, " --graded 1"), ("-gradedtruth-mix", .5, " --graded 2"))],
    # chart J (second SFT seed, 2000 iterations)
    run("O", O, "rep1"), run("E4-M", S(EARLY), "rep1"), run("E4-M-graded-mix", GM, "rep1"),
    *[run("E4-M", S(EARLY), seed=s, iters=2000) for s in (0, 1, 2)], run("E4-M-graded-mix", GM, iters=2000),
    run("E4-M-injsub", S(EARLY, extra=f"{INJ} substitute"), iters=2000),
    run("E4-M", S(EARLY), iters=2000, rng="r12-24"),
    run("E4-M-injsub", S(EARLY, extra=f"{INJ} substitute"), iters=2000, rng="r12-24"),
]
OLD_A = (f"--ckpt {V2}/ckpts/sweep_fixrep2_h64_s0.pt --out {V2}/runs/sweep_fixrep2_h64_P-M_s0 --kind S --credit per_step --lam 1 "
         f"--sweep-run P-M --seed 0 --H-train 8 --H-eval 8 16 32 64 --probe-H 8 --G 16 --B 32 --iters 800 {DENSE}")


def validate(cfg, base):
    """Called by grpo for LG- runs: only gate-passing lowgate checkpoints, and coherent rewards."""
    from length_gen2.lowgate_sft import SCHEME
    a = base.get("audit", {})
    if a.get("scheme") != SCHEME or not a.get("gate", {}).get("pass"):
        raise RuntimeError("LG runs require a passed lowgate SFT")
    if cfg.temperature != 1. or cfg.eval_main_H not in cfg.H_eval:
        raise ValueError("LG runs sample at temperature 1 and score eval_main_H")
    if (cfg.kind == "O") != (cfg.lam == 0.) or not 0 <= cfg.lam <= 1:
        raise ValueError("outcome-only means lam = 0, and only then")
    placed = cfg.at in ("random4", "quarter") or bool(cfg.corrupt_steps) or cfg.sweep_run[:5] in ("LG-B1", "LG-B3")
    if (cfg.defect == "wrong_target") != placed or (cfg.corrupt_steps and cfg.at not in ("fixed", "fixed_last")):
        raise ValueError("corruption settings disagree")
    if cfg.corrupt_steps and max(cfg.corrupt_steps) >= min(cfg.H_train) + (cfg.at == "fixed_last"):
        raise ValueError("a corrupted step would be the final step or beyond it")


def curve(gate, name):
    with open(os.path.join(REPO, ROOT, gate, "runs", name, "history.jsonl")) as f:
        ev = [r for r in map(json.loads, f) if r["kind"] == "eval"]
    return np.array([r["iter"] for r in ev]), np.array([r["sampled"]["uniform_H16"]["final_acc"] for r in ev])


def decide(gate):
    """Speed = iterations for sampled 16-swap success to reach 50% (interpolated; never -> inf), ties broken by the mean
    success over training."""
    out = {}
    for label, names in (("outcome", ["rep_O_s0"]), ("clean_per_step", ["rep_P-M_s0"]), ("clean_trajectory", ["rep_P-T_s0"])):
        cs = [curve(gate, n) for n in names]
        it, y = cs[0][0], np.mean([c[1] for c in cs], 0)
        hit = np.flatnonzero(y >= .5)
        if len(hit) and hit[0] > 0:
            i = hit[0]
            t = float(it[i - 1] + (.5 - y[i - 1]) / (y[i] - y[i - 1]) * (it[i] - it[i - 1]))
        else:
            t = 0. if len(hit) else None
        out[label] = {"iters_to_50": t, "mean_success": float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(it)) / it[-1]), "start": float(y[0]), "final": float(y[-1])}
    key = lambda k: (float("inf") if out[k]["iters_to_50"] is None else out[k]["iters_to_50"], -out[k]["mean_success"])
    out["fastest"] = min(("outcome", "clean_per_step", "clean_trajectory"), key=key)
    with open(os.path.join(REPO, ROOT, gate, "decision.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


def sft_job(gate, sft):
    init = f"{V2}/ckpts/sweep_fixrep_h64_s0.pt"
    flags = {"rep": REP, "rep1": f"{REP} --seed 1", "norep": NOREP}[sft]
    out = f"{ROOT}/{gate}/ckpts/{sft}.pt"
    return f"sft_{sft}", "lowgate_sft", f"--init {init} --out {out} {GATES[gate]} {flags}", out, f"{ROOT}/{gate}/logs"


def jobs_for(gate, runs, iters=None):
    """iters caps 800-iteration runs; rerunning with a larger value resumes them from their last checkpoint."""
    seen, out = set(), []
    for name, sft, flags in runs:
        if sft not in seen:
            seen.add(sft)
            out.append(sft_job(gate, sft))
        d = f"{ROOT}/{gate}/runs/{name}"
        if iters:
            flags = flags.replace("--iters 800 ", f"--iters {iters} ")
        out.append((name, "grpo", f"--ckpt {ROOT}/{gate}/ckpts/{sft}.pt --out {d} {flags}", f"{d}/DONE", f"{ROOT}/{gate}/logs"))
    return out


def finished(mod, args, done):
    done = os.path.join(REPO, done)
    if not os.path.exists(done):
        return False
    if mod == "grpo":
        with open(os.path.join(os.path.dirname(done), "config.json")) as f:
            if json.load(f)["iters"] < int(args.split("--iters ")[1].split()[0]):
                os.remove(done)      # shorter pass: let grpo resume it
                return False
    return True


def say(*a):
    print(time.strftime("[%m-%d %H:%M]"), *a, flush=True)


def execute(jobs):
    for i, (name, mod, args, done, logs) in enumerate(jobs, 1):
        if finished(mod, args, done):
            say(f"{i}/{len(jobs)} {name}: done, skipping")
            continue
        for d in (logs, os.path.dirname(args.split("--out ")[1].split()[0])):
            os.makedirs(os.path.join(REPO, d), exist_ok=True)
        log, t = os.path.join(REPO, logs, f"{name}.log"), time.time()
        say(f"{i}/{len(jobs)} {name}: start")
        with open(log, "a") as f:
            f.write(f"$ {mod} {args}\n"); f.flush()
            code = subprocess.run([sys.executable, "-m", f"length_gen2.{mod}", *shlex.split(args)], cwd=REPO, stdout=f, stderr=subprocess.STDOUT).returncode
        if code:
            sys.exit(f"FAILED {name} (exit {code}); see {log}\n" + "".join(open(log).readlines()[-12:]))
        say(f"{i}/{len(jobs)} {name}: finished in {(time.time() - t) / 60:.1f} min")


def chart_1600_jobs(gate, chart, sft="rep"):
    """Copy each 800-iteration run (chart E uses those models) and continue the copy; training resumes exactly."""
    for tag, flags in chart:
        src, dst = (os.path.join(REPO, ROOT, gate, "runs", run(tag, flags, sft, iters=n)[0]) for n in (800, 1600))
        if os.path.exists(os.path.join(dst, "ckpt_latest.pt")):
            continue
        with open(os.path.join(src, "config.json")) as f:
            if json.load(f)["iters"] != 800 or not os.path.exists(os.path.join(src, "DONE")):
                raise RuntimeError(f"{src} has not finished 800 iterations")
        os.makedirs(dst, exist_ok=True)
        for name in ("history.jsonl", "ckpt_latest.pt"):      # the checkpoint last: it marks a complete copy
            shutil.copy2(os.path.join(src, name), os.path.join(dst, name + ".tmp"))
            os.replace(os.path.join(dst, name + ".tmp"), os.path.join(dst, name))
    return jobs_for(gate, [run(t, f, sft, iters=1600) for t, f in chart])


def others():
    """PIDs of length_gen2 training that this queue did not start."""
    ps = subprocess.run(["ps", "-Ao", "pid=,command="], capture_output=True, text=True).stdout.splitlines()
    return [p.split()[0] for p in ps if "python" in p.lower() and any(f"-m length_gen2.{m}" in p for m in ("local_run", "pretrain", "grpo"))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", nargs="?", choices=("core", "verifiers", "extend", "chartI", "chartK", "kdose", "klast", "audit", "norepK", "extras"), default="core")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    old = [("old_chart_A_P-M", "grpo", OLD_A, f"{V2}/runs/sweep_fixrep2_h64_P-M_s0/DONE", f"{ROOT}/logs")]
    if a.dry:
        for j in old + jobs_for("gate1", CORE + VERIFIERS + EXTRAS):
            print(j[0], "|", j[1], j[2])
        return
    import torch
    if not torch.backends.mps.is_available():
        sys.exit("Mac GPU (MPS) not available")
    if others():
        say("waiting for other length_gen2 training to finish, pids", others())
        while others():
            time.sleep(30)
    final = os.path.join(REPO, ROOT, "final_gate.txt")
    if a.phase != "core":
        with open(final) as f:
            gate = f.read().strip()
        execute({"verifiers": lambda: jobs_for(gate, VERIFIERS, 400), "extend": lambda: jobs_for(gate, CORE + VERIFIERS),
                 "chartI": lambda: chart_1600_jobs(gate, CHART_I), "chartK": lambda: chart_1600_jobs(gate, CHART_K), "kdose": lambda: jobs_for(gate, K_DOSE), "klast": lambda: jobs_for(gate, K_LAST), "audit": lambda: jobs_for(gate, AUDIT),
                 "norepK": lambda: jobs_for(gate, K_DOSE_NOREP) + chart_1600_jobs(gate, [("E4-T", S(EARLY, T))], "norep")[1:], "extras": lambda: jobs_for(gate, EXTRAS)}[a.phase]())
        return say("COMPLETE", a.phase, gate)
    execute(old)
    gate = "gate1"
    execute(jobs_for(gate, DECISION, 400))
    d = decide(gate); say("decision", gate, json.dumps(d))
    if d["fastest"] == "outcome":
        gate = "gate2"
        say("outcome-only learned fastest; one rerun with the retweaked gate")
        execute(jobs_for(gate, DECISION, 400))
        say("decision", gate, json.dumps(decide(gate)))
    with open(final, "w") as f:
        f.write(gate)
    execute(jobs_for(gate, CORE, 400))
    say("COMPLETE core", gate)


if __name__ == "__main__":
    main()

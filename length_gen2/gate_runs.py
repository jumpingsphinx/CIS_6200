"""Audit a start model, then train with the fix: per-step credit, the steps the audit flags credited by the final result.

    python -m length_gen2.gate_runs --dry            # print the jobs
    caffeinate -i python -m length_gen2.gate_runs    # norep, then rep (about 17 minutes per audit and run on the Mac)
    caffeinate -i python -m length_gen2.gate_runs --sft rep

For each start model and each corrupted block (steps 1-4, steps 12-15): outcome_audit on the start model with that
verifier, then the per-step run of lowgate.py with --gate-steps set to the steps the audit flagged. The run is
<sft>_<E4|L4>-M-gate_s0, 800 iterations, every other flag as in <sft>_<E4|L4>-M_s0. The list comes from the audit's
JSON, never from the corrupted steps; an audit that flags nothing gets no run. Last, two control audits per start
model, where the rule should flag nothing: the clean verifier and four random steps.

With --n 8192 the audits use 8192 prompts instead of 2048 (the rule and its thresholds unchanged); they go to
results/outcome_audit/n8192 and the runs are <sft>_<E4|L4>-M-gate-n8192_s0, so the 2048 results stay as they are.

Audits go to results/outcome_audit, runs and logs to results/recovery_lowgate/<final gate>. Resumable: finished
audits and runs are skipped.
"""
import argparse
import json
import os
import time

from length_gen2.lowgate import EARLY, LATE, REPO, ROOT, S, execute, others, run, say

AUDITS = "length_gen2/results/outcome_audit"
BLOCKS = (("E4", EARLY), ("L4", LATE))
CONTROLS = (("clean", ""), ("R4", "--defect wrong_target --at random4"))


N = 2048                        # prompts per audit (outcome_audit's default); --n changes it


def audit_job(gate, sft, tag, where):
    d, n = (AUDITS, "") if N == 2048 else (f"{AUDITS}/n{N}", f"--n {N} ")
    out = f"{d}/{sft}_{tag}.json"
    return f"audit_{sft}_{tag}", "outcome_audit", f"--ckpt {ROOT}/{gate}/ckpts/{sft}.pt --out {out} {n}{where}".strip(), out, f"{d}/logs"


def block(steps):
    return f"--defect wrong_target --at fixed --corrupt-steps {' '.join(map(str, steps))}"


def gated_job(gate, sft, tag, steps, flagged):
    name, _, flags = run(f"{tag}-M-gate" + ("" if N == 2048 else f"-n{N}"), S(steps, extra="--gate-steps " + " ".join(map(str, flagged))), sft)
    d = f"{ROOT}/{gate}/runs/{name}"
    return name, "grpo", f"--ckpt {ROOT}/{gate}/ckpts/{sft}.pt --out {d} {flags}", f"{d}/DONE", f"{ROOT}/{gate}/logs"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sft", nargs="*", default=["norep", "rep"], choices=("norep", "rep"))
    ap.add_argument("--n", type=int, default=2048, help="prompts per audit; other than 2048, audits go to outcome_audit/n<n> and runs are named <sft>_<E4|L4>-M-gate-n<n>_s0")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    global N
    N = a.n
    with open(os.path.join(REPO, ROOT, "final_gate.txt")) as f:
        gate = f.read().strip()
    pairs = [(sft, tag, steps) for sft in a.sft for tag, steps in BLOCKS]
    controls = [audit_job(gate, sft, tag, where) for sft in a.sft for tag, where in CONTROLS]
    if a.dry:
        for sft, tag, steps in pairs:
            for j in (audit_job(gate, sft, tag, block(steps)), gated_job(gate, sft, tag, steps, ["<steps the audit flags>"])):
                print(j[0], "|", j[1], j[2])
        for j in controls:
            print(j[0], "|", j[1], j[2])
        return
    if others():
        say("waiting for other length_gen2 training to finish, pids", others())
        while others():
            time.sleep(30)
    for sft, tag, steps in pairs:
        job = audit_job(gate, sft, tag, block(steps))
        execute([job])
        with open(os.path.join(REPO, job[3])) as f:
            res = json.load(f)
        say(f"{sft} {tag}: single pass flags {res['single']}, iterated flags {res['iterated']}, corrupted {list(steps)}")
        if res["iterated"]:
            execute([gated_job(gate, sft, tag, steps, res["iterated"])])
        else:
            say(f"{sft} {tag}: the audit flagged nothing, so there is no gated run")
    execute(controls)
    for name, _, _, out, _ in controls:
        with open(os.path.join(REPO, out)) as f:
            say(f"{name}: iterated flags {json.load(f)['iterated']} (expected none)")
    say("COMPLETE gate_runs", gate)


if __name__ == "__main__":
    main()

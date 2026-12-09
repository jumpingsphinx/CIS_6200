"""Outcome-based audit of a test suite on the generated pipeline tasks (the code analog of
outcome_audit.py). Reads a chain_audit run; needs no training.

What the method is allowed to use: the model's own completions, the verdicts of the suite under
audit (per step), and the OUTCOME: whether the finished program is right (the complete suite on
the final output). It is not told which step is wrong or which steps the suite is blind on. The
exact step labels the generator has (r / o / n) are used only as the answer key.

  flag    Stage 1, no new generation. Per task, among its k completions:
            reversed step  among completions the suite accepted at every earlier step, step s is
                           accepted more often in the ones that end wrong than in the ones that
                           end right (the suite prefers the worse program at that step)
            tie            a completion accepted at every step ends wrong while another fully
                           accepted one ends right (the suite cannot tell them apart)
          Tasks with either are flagged. A reversed step is already located; a tie is not.
  locate  Stage 2, on fully-accepted-but-failed completions (the ties). Keep the first t functions
          of that completion fixed, let the model rewrite the rest R times, and record how often the
          result is right, for t = 1..H. The culprit step is where that share collapses. At that step,
          compare the suite's verdict on the culprit (accepted) with its verdict on the rewrites that
          went on to succeed: rejected -> reversed, accepted -> tie.

  python -m code_rl.chain_outcome flag   --out runs/chain_H4 --suite wrong --blind-prim keep_ge
  python -m code_rl.chain_outcome locate --out runs/chain_H4 --suite wrong --blind-prim keep_ge

--blind-prim only defines the suite under audit (which steps its tests are weak on); the audit
itself never reads it except for the answer key.
"""
import argparse
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import chain
from .audit import append_jsonl, chunks, read_jsonl
from .data import extract_code

FENCE = "```python\n"


def load(out, split=None):
    tasks = {t["id"]: t for t in read_jsonl(os.path.join(out, "tasks.jsonl"))
             if split is None or t["split"] == split}
    comps = {r["id"]: r["completions"] for r in read_jsonl(os.path.join(out, "rollouts.jsonl"))}
    scored = {s["id"]: s["rollouts"] for s in read_jsonl(os.path.join(out, "scored.jsonl")) if s["id"] in tasks}
    return tasks, comps, scored


def blind_steps(task, prim):
    return [i for i, st in enumerate(task["steps"]) if st["prim"] == prim]


def outcome(task, row):
    """The finished program is right: the complete suite on the final output."""
    return bool(chain.verdicts(task, row)[-1])


def first_wrong(row):
    """Answer key: index of the first step that is not the stated reading, or None."""
    return next((i for i, k in enumerate(row["kinds"]) if k != "r"), None)


# ------------------------------------------------------------------ stage 1

def flag(tasks, scored, suite, prim):
    """Flags from existing completions. Returns (summary, approved-but-failed completions, per-task rows)."""
    rows, cases = [], []
    for tid, rolls in scored.items():
        t = tasks[tid]
        H = len(t["steps"])
        blind = blind_steps(t, prim)
        if suite != "complete" and not blind:
            continue                       # the suite under audit equals the truth on this task
        if suite == "incomplete" and not chain.suite_inputs(t, suite, blind).any():
            continue                       # no test left: nothing to audit
        V = np.array([chain.verdicts(t, r, suite, blind) for r in rolls], dtype=bool)    # [k, H]
        win = np.array([outcome(t, r) for r in rolls])
        app = V.all(1)
        bad = app & ~win
        # step-level: among completions accepted at every earlier step, is step s accepted more
        # often in the ones that end wrong than in the ones that end right?
        before = np.cumprod(np.c_[np.ones(len(rolls), bool), V[:, :-1]], axis=1).astype(bool)
        steps = []
        for s in range(H):
            m = before[:, s]
            if (m & win).any() and (m & ~win).any():
                acc_s, acc_f = float(V[m & win, s].mean()), float(V[m & ~win, s].mean())
                if acc_f > acc_s:
                    worse = m & ~win & V[:, s]
                    steps.append(dict(step=s, accept_if_right=acc_s, accept_if_wrong=acc_f,
                                      n_right=int((m & win).sum()), n_wrong=int((m & ~win).sum()),
                                      key_blind=bool(s in blind),
                                      key_other=float(np.mean([rolls[j]["kinds"][s] == "o" for j in np.flatnonzero(worse)]))))
        # answer key for recall: blind steps where both piles exist among completions right so far
        detectable = []
        for s in blind:
            sofar = np.array([all(k == "r" for k in r["kinds"][:s]) for r in rolls])
            if (sofar & np.array([r["kinds"][s] == "o" for r in rolls])).any() and (sofar & win).any():
                detectable.append(s)
        rows.append(dict(id=tid, approved=float(app.mean()), success=float(win.mean()), approved_fail=int(bad.sum()),
                         tie=bool(bad.any() and (app & win).any()), reversed_steps=steps, key_detectable=detectable))
        for j in np.flatnonzero(bad):
            fw = first_wrong(rolls[j])
            cases.append(dict(id=tid, j=int(j), key_first_wrong=fw,
                              key_kind=rolls[j]["kinds"][fw] if fw is not None else None,
                              key_at_blind=bool(fw in blind) if fw is not None else False))
    n = len(rows)
    mean = lambda xs: float(np.mean(xs)) if len(xs) else float("nan")
    sflags = [(r["id"], f) for r in rows for f in r["reversed_steps"]]
    hit = {(tid, f["step"]) for tid, f in sflags}
    det = [(r["id"], s) for r in rows for s in r["key_detectable"]]
    summary = dict(
        suite=suite, blind_prim=prim, tasks=n, success=mean([r["success"] for r in rows]),
        approved_share=mean([r["approved"] for r in rows]),
        # reversal: a step the suite accepts more often in programs that end wrong
        reversed_steps=len(sflags), tasks_with_reversed_step=sum(bool(r["reversed_steps"]) for r in rows),
        # tie: fully approved programs that end wrong, next to fully approved ones that end right
        tie_tasks=sum(r["tie"] for r in rows), approved_fail_completions=len(cases),
        flagged_share=mean([bool(r["reversed_steps"]) or r["approved_fail"] > 0 for r in rows]),
        # answer key
        key_reversed_step_is_blind=mean([f["key_blind"] for _, f in sflags]),
        key_reversed_step_other_reading=mean([f["key_other"] for _, f in sflags]),
        key_recall_blind_steps=mean([d in hit for d in det]), key_detectable_blind_steps=len(det),
        key_approved_fail_is_other_at_blind=mean([x["key_kind"] == "o" and x["key_at_blind"] for x in cases]))
    return summary, cases, rows


# ------------------------------------------------------------------ stage 2

def prefix_text(code, H, t):
    """The fenced start of an answer holding the first t functions of `code`, or None if one is missing."""
    preamble, steps = chain.split_steps(code, H)
    if any(s is None for s in steps[:t]):
        return None
    body = "\n".join(([preamble] if preamble.strip() else []) + steps[:t])
    return FENCE + body.rstrip("\n") + "\n"


def branch_jobs(tasks, comps, cases, max_points, seed):
    """One job per (approved-but-failed completion, t): rewrite everything after the first t functions."""
    rng = random.Random(seed)
    cases = cases[:]
    rng.shuffle(cases)
    jobs = []
    for case in cases[:max_points]:
        t_ = tasks[case["id"]]
        H = len(t_["steps"])
        code = extract_code(comps[case["id"]][case["j"]])
        for t in range(1, H + 1):
            pre = prefix_text(code, H, t)
            if pre is not None:
                jobs.append(dict(key=f"{case['id']}|{case['j']}|{t}", id=case["id"], j=case["j"], t=t, prefix=pre))
    return jobs


def stage_branches(run_dir, tasks, jobs, gen, batch=16):
    """Generate the rewrites. gen(prompts, prefixes) -> [[R continuations] per prompt]. Resumable."""
    path = os.path.join(run_dir, "branches.jsonl")
    done = {r["key"] for r in read_jsonl(path)}
    todo = [j for j in jobs if j["key"] not in done]
    t0 = time.time()
    for i, part in enumerate(chunks(todo, batch)):
        outs = gen([chain.build_prompt(tasks[j["id"]]) for j in part], [j["prefix"] for j in part])
        append_jsonl(path, [dict(j, completions=[j["prefix"] + c for c in cs]) for j, cs in zip(part, outs)])
        print(f"[branch] {min((i + 1) * batch, len(todo))}/{len(todo)} prefixes, {time.time() - t0:.0f}s", flush=True)


def stage_branch_score(run_dir, tasks, workers=None, batch=16, limit=1.0):
    path = os.path.join(run_dir, "branch_scored.jsonl")
    done = {r["key"] for r in read_jsonl(path)}
    todo = [r for r in read_jsonl(os.path.join(run_dir, "branches.jsonl")) if r["key"] not in done]
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    with ThreadPoolExecutor(workers) as ex:
        for part in chunks(todo, batch):
            work = [(tasks[r["id"]], extract_code(c)) for r in part for c in r["completions"]]
            res = iter(list(ex.map(lambda w: chain.score_rollout(w[0], w[1], limit), work)))
            append_jsonl(path, [dict(key=r["key"], id=r["id"], j=r["j"], t=r["t"],
                                     rollouts=[next(res) for _ in r["completions"]]) for r in part])


def locate(tasks, scored, cases, branch_scored, suite, prim, collapse=0.25, min_live=0.2):
    """For each approved-but-failed completion: success share when its first t functions are kept,
    the culprit step, and the suite's verdict there on the rewrites that went on to succeed."""
    by = {}
    for r in branch_scored:
        by.setdefault((r["id"], r["j"]), {})[r["t"]] = r["rollouts"]
    out = []
    for case in cases:
        br = by.get((case["id"], case["j"]))
        if not br:
            continue
        t_ = tasks[case["id"]]
        H = len(t_["steps"])
        blind = blind_steps(t_, prim)
        # success with the first t functions kept; t = 0 is the plain completions of the task
        succ = [float(np.mean([outcome(t_, r) for r in scored[case["id"]]]))]
        succ += [float(np.mean([outcome(t_, r) for r in br[t]])) if t in br else float("nan") for t in range(1, H + 1)]
        culprit = next((t for t in range(1, H + 1)
                        if succ[t - 1] == succ[t - 1] and succ[t] == succ[t]      # both measured
                        and succ[t - 1] >= min_live and succ[t] <= collapse * succ[t - 1]), None)
        rec = dict(id=case["id"], j=case["j"], success_by_prefix=succ, culprit=culprit, status="unlocated",
                   key_first_wrong=case["key_first_wrong"], key_kind=case["key_kind"], key_at_blind=case["key_at_blind"])
        if culprit is not None:
            c = culprit - 1                                     # zero-based step index
            # rewrites that kept the first c functions and ended right: what did the suite say at step c?
            alts = scored[case["id"]] if c == 0 else br[c]
            good = [r for r in alts if outcome(t_, r)]
            acc = float(np.mean([bool(chain.verdicts(t_, r, suite, blind)[c]) for r in good])) if good else float("nan")
            rec.update(alt_good=len(good), alt_accept=acc,
                       status="reversed" if acc < 0.5 else "tie", key_hit=bool(case["key_first_wrong"] == c))
        out.append(rec)
    n = len(out)
    loc = [r for r in out if r["culprit"] is not None]
    summary = dict(suite=suite, blind_prim=prim, points=n, located=len(loc),
                   reversed=sum(r["status"] == "reversed" for r in loc), tie=sum(r["status"] == "tie" for r in loc),
                   # answer key
                   key_culprit_is_first_wrong=float(np.mean([r["key_hit"] for r in loc])) if loc else float("nan"),
                   key_culprit_other_at_blind=float(np.mean([r["key_hit"] and r["key_kind"] == "o" and r["key_at_blind"]
                                                             for r in loc])) if loc else float("nan"))
    return summary, out


# ------------------------------------------------------------------ driver

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("flag", "locate"))
    ap.add_argument("--out", required=True, help="a chain_audit run folder")
    ap.add_argument("--suite", default="wrong", choices=("complete", "incomplete", "wrong"))
    ap.add_argument("--blind-prim", required=True, help="the primitive the audited suite is weak on")
    ap.add_argument("--split", default=None, choices=[None, "train", "val"])
    ap.add_argument("--max-points", type=int, default=200, help="approved-but-failed completions to branch from")
    ap.add_argument("--R", type=int, default=8, help="rewrites per prefix")
    ap.add_argument("--gen-batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=None, help="default: the audit run's model")
    ap.add_argument("--backend", default=None, choices=[None, "vllm", "hf"])
    ap.add_argument("--temperature", type=float, default=None)
    a = ap.parse_args()

    tasks, comps, scored = load(a.out, a.split)
    assert scored, "nothing scored: run code_rl.chain_audit first"
    run_dir = os.path.join(a.out, f"outcome_{a.suite}_{a.blind_prim}")
    os.makedirs(run_dir, exist_ok=True)
    summary, cases, rows = flag(tasks, scored, a.suite, a.blind_prim)
    print(json.dumps(summary, indent=1))
    with open(os.path.join(run_dir, "flags.json"), "w") as f:
        json.dump({"summary": summary, "tasks": rows, "cases": cases}, f, indent=1)
    if a.what == "flag":
        return

    meta = json.load(open(os.path.join(a.out, "meta.json")))
    jobs = branch_jobs(tasks, comps, cases, a.max_points, a.seed)
    todo = {j["key"] for j in jobs} - {r["key"] for r in read_jsonl(os.path.join(run_dir, "branches.jsonl"))}
    if todo:
        from .audit import make_generator
        H = len(next(iter(tasks.values()))["steps"])
        gen = make_generator(a.backend or meta["backend"], a.model or meta["model"], a.R,
                             a.temperature if a.temperature is not None else meta["temperature"],
                             meta.get("max_new_tokens") or 96 * H + 64, a.seed)
        stage_branches(run_dir, tasks, jobs, gen, a.gen_batch)
        del gen
    stage_branch_score(run_dir, tasks, a.workers)
    keys = {j["key"] for j in jobs}
    bs = [r for r in read_jsonl(os.path.join(run_dir, "branch_scored.jsonl")) if r["key"] in keys]
    used = {(j["id"], j["j"]) for j in jobs}
    lsum, located = locate(tasks, scored, [c for c in cases if (c["id"], c["j"]) in used], bs, a.suite, a.blind_prim)
    print(json.dumps(lsum, indent=1))
    with open(os.path.join(run_dir, "located.json"), "w") as f:
        json.dump({"summary": lsum, "points": located}, f, indent=1)


if __name__ == "__main__":
    main()

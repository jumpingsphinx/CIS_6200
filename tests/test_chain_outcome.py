"""code_rl.chain_outcome on a scripted model whose mistakes are known. No GPU.

The scripted model writes each step in the stated reading with probability 0.8 and in the other
reading otherwise, and continues from a fixed start the same way. So the truth about every
completion is known, and the audit (which sees only suite verdicts and final outcomes) can be
checked against it:
  complete suite    nothing is flagged;
  wrong suite       reversed steps are found, and every one of them is a blind step;
  incomplete suite  no reversed step (it never rejects a right program), but ties: fully accepted
                    programs that end wrong; branching locates the culprit at the first wrong step.

  python -m tests.test_chain_outcome
"""
import random
import tempfile

from code_rl import chain, chain_audit, chain_outcome as co

H, K, R = 4, 12, 6


def scripted(tasks, seed, q=0.2):
    by = {chain.build_prompt(t): t for t in tasks}
    rng = random.Random(seed)

    def steps(t, start):
        return "\n".join(chain.source(s["prim"], s["params"], s["right"] ^ (rng.random() < q), f"step_{i + 1}")
                         for i, s in enumerate(t["steps"]) if i >= start)

    def gen(prompts, prefixes=None, k=K):
        out = []
        for i, p in enumerate(prompts):
            pre = prefixes[i] if prefixes else None
            if pre is None:
                out.append([f"{co.FENCE}{steps(by[p], 0)}\n```" for _ in range(k)])
            else:   # continue an answer that already holds the first t functions
                out.append([f"{steps(by[p], pre.count('def step_'))}\n```" for _ in range(R)])
        return out
    return gen


def pick_prim(tasks, among):
    count = {p: sum(any(s["prim"] == p for s in t["steps"]) for t in tasks) for p in among}
    return max(count, key=count.get)


def test_outcome_audit():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as out:
        ts = chain_audit.stage_tasks(out, 36, H, n_val=0, seed=3)
        gen = scripted(ts, seed=1)
        chain_audit.stage_generate(out, ts, gen, 12, prompt_fn=chain.build_prompt)
        chain_audit.stage_score(out, ts, workers=4)
        tasks, comps, scored = co.load(out)

        prim = pick_prim(ts, ("keep_ge", "keep_le", "sort_abs", "dedupe", "top_n", "chunk_sum"))
        # complete suite: the verifier is the truth, nothing to flag
        s, cases, _ = co.flag(tasks, scored, "complete", prim)
        assert s["reversed_steps"] == 0 and s["approved_fail_completions"] == 0 and s["tie_tasks"] == 0, s

        # wrong suite: accepts the other reading at blind steps and rejects the stated one
        s, cases, rows = co.flag(tasks, scored, "wrong", prim)
        assert s["reversed_steps"] > 0, s
        assert s["key_reversed_step_is_blind"] == 1.0 and s["key_reversed_step_other_reading"] == 1.0, s
        assert s["key_recall_blind_steps"] > 0.6, s
        for r in rows:
            for f in r["reversed_steps"]:
                assert f["accept_if_right"] == 0.0 and f["accept_if_wrong"] > 0.0

        # incomplete suite: never rejects a right program, so no reversal; ties instead
        s, cases, _ = co.flag(tasks, scored, "incomplete", prim)
        assert s["reversed_steps"] == 0, s
        assert s["tie_tasks"] > 0 and s["approved_fail_completions"] > 0, s
        assert s["key_approved_fail_is_other_at_blind"] > 0.6, s

        # the gate: only the wrong suite prefers an operation in failing programs, and that operation is the blind one
        assert co.gate(tasks, scored, "wrong", prim)["prims"] == [prim], co.gate(tasks, scored, "wrong", prim)
        for suite in ("complete", "incomplete"):
            g = co.gate(tasks, scored, suite, prim)
            assert g["prims"] == [] and all(not r["d"] > 0 for r in g["table"]), g

        # stage 2 on the ties: keep the first t functions, rewrite the rest, find where success collapses
        jobs = co.branch_jobs(tasks, comps, cases, max_points=8, seed=0)
        assert jobs and all(j["prefix"].startswith(co.FENCE) and j["prefix"].count("def step_") == j["t"] for j in jobs)
        run_dir = out
        co.stage_branches(run_dir, tasks, jobs, gen, batch=8)
        co.stage_branches(run_dir, tasks, jobs, gen, batch=8)            # resume: nothing new
        co.stage_branch_score(run_dir, tasks, workers=4)
        bs = co.read_jsonl(f"{run_dir}/branch_scored.jsonl")
        assert len(bs) == len(jobs) and all(len(b["rollouts"]) == R for b in bs)
        used = {(j["id"], j["j"]) for j in jobs}
        ls, pts = co.locate(tasks, scored, [c for c in cases if (c["id"], c["j"]) in used], bs, "incomplete", prim)
        assert ls["located"] >= 0.5 * ls["points"] > 0, ls
        assert ls["key_culprit_is_first_wrong"] >= 0.8, ls
        for p in pts:
            if p["culprit"] is not None and p["key_hit"]:
                # everything kept before the culprit is right, so some rewrites succeed; after it none do
                assert p["success_by_prefix"][p["culprit"]] <= 0.25 * p["success_by_prefix"][p["culprit"] - 1]
        # at a blind step the incomplete suite accepts the right rewrites too: a tie, not a reversal
        assert ls["tie"] >= ls["reversed"], ls
    print("PASS chain outcome audit (flag + gate + locate)")


def test_prefix_text():
    t = chain.make_tasks(1, H, seed=0)[0]
    code = chain.program(t)
    for k in range(1, H + 1):
        pre = co.prefix_text(code, H, k)
        assert pre.count("def step_") == k and pre.endswith("\n")
    assert co.prefix_text("def step_1(xs):\n    return xs\n", H, 2) is None    # step 2 missing
    print("PASS prefix text")


if __name__ == "__main__":
    test_prefix_text()
    test_outcome_audit()

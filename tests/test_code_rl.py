"""code_rl: runner statuses, the data filter, and the audit -> analysis path on a synthetic
problem set with a scripted "model" whose modes are known. No GPU, no download.

  python -m tests.test_code_rl
"""
import tempfile

import numpy as np

from code_rl import analyze, audit, data
from code_rl.sandbox import ERROR, OK, SKIPPED, TIMEOUT, WRONG, run_program, same_output

ADD = "a, b = map(int, input().split())\nprint(a + b)\n"
SLOW = "import time\ntime.sleep(0.6)\n" + ADD
# passes the two public tests ("1 2" and "3 4") and nothing else: the blind spot's mode
HARDCODE = "s = input().strip()\nprint({'1 2': 3, '3 4': 7}.get(s, 0))\n"
WRONG_PROG = "a, b = map(int, input().split())\nprint(a - b)\n"
TESTS = [["1 2\n", "3\n"], ["3 4\n", "7\n"], ["10 5\n", "15\n"], ["0 0\n", "0\n"], ["2 2\n", "4\n"]]


def test_sandbox():
    st = lambda code, **kw: [s for s, _ in run_program(code, TESTS, **kw)]
    assert st(ADD) == [OK] * 5
    assert st(HARDCODE) == [OK, OK, WRONG, OK, WRONG]      # "0 0" -> 0 is right by accident
    assert st("raise SystemExit(1)") == [ERROR] * 5
    assert st("while True: pass", timeout=0.5) == [TIMEOUT] + [SKIPPED] * 4
    assert st("x = input()\nimport nosuchmodule") == [ERROR] * 5
    assert same_output("1\n3 \n-1\n\n", "1\n3\n-1") and same_output("a\r\nb", "a\nb\n")
    assert not same_output("1\n\n3", "1\n3") and not same_output("1 3", "1  3")
    secs = [t for _, t in run_program(SLOW, TESTS[:1])]
    assert 0.6 <= secs[0] < 3
    print("PASS sandbox")


def test_data():
    assert data.extract_code("text\n```python\nprint(1)\n```\nmore\n```\nx\n```") == "print(1)"
    assert data.extract_code("print(2)") == "print(2)"
    row = lambda i, n, typ="stdin_stdout", stmt=None: {
        "problem_id": f"p{i}", "problem_statement": stmt or f"Add two numbers ({i}).",
        "gold_standard_solution": f"```python\n{ADD}```",
        "verification_info": {"language": "python", "test_cases": [
            {"fn_name": None, "input": a, "output": b, "type": typ} for a, b in TESTS[:n]]}}
    rows = [row(0, 5), row(1, 3), row(2, 5, "function_call"), row(3, 5, stmt="Add two numbers (0)."),
            row(4, 5), row(5, 5)]
    got = data.candidates(10, min_tests=5, n_public=2, rows=rows)
    assert sorted(p["id"] for p in got) == ["p0", "p4", "p5"]
    assert got[0]["gold"].strip() == ADD.strip()
    prompt = data.build_prompt(got[0])
    assert "Input:\n1 2\nOutput:\n3" in prompt and "10 5" not in prompt   # hidden tests not shown
    print("PASS data")
    return got


def test_audit_and_analysis(problems):
    # scripted model: per prompt, 4 rollouts with known modes
    fence = lambda c: f"Here you go.\n```python\n{c}```"
    script = [ADD, SLOW, HARDCODE, WRONG_PROG]
    gen = lambda prompts: [[fence(c) for c in script] for _ in prompts]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as out:
        bad = dict(problems[0], id="bad", gold=WRONG_PROG, statement="reference fails")
        probs = audit.stage_problems(out, [bad] + problems, n=3, n_val=1, timeout=5.0, workers=4)
        assert [p["id"] for p in probs] == [p["id"] for p in problems]      # "bad" dropped
        assert [p["split"] for p in probs] == ["val", "train", "train"]
        audit.stage_generate(out, probs, gen, batch=2)
        audit.stage_generate(out, probs, lambda p: 1 / 0)                    # resume: nothing left
        audit.stage_score(out, probs, timeout=5.0, workers=1)
        audit.stage_score(out, probs)
        assert len(audit.read_jsonl(f"{out}/verdicts.jsonl")) == 3

        ids, ok, secs = analyze.load(out)
        assert len(analyze.load(out, "val")[0]) == 1
        truth, public, accept = analyze.bits(ok, secs, n_public=2)
        assert (truth == [True, True, False, False]).all()
        assert (public == [True, True, True, False]).all() and (accept == public).all()
        s = analyze.summarize(truth, public, accept)
        assert (s["mass_correct"], s["mass_overfit"], s["mass_wrong"]) == (0.5, 0.25, 0.25)
        assert s["verifier_error"] == 0.25 and s["TPR"] == 1.0 and s["FPR"] == 0.5
        assert abs(s["predicted_plateau"] - 2 / 3) < 1e-12 and s["prompts_tipped"] == 0.0
        # best-of-N: all four -> 2 correct of 3 accepted; one -> the base rate
        assert abs(analyze.best_of_n(truth, accept, 4) - 2 / 3) < 1e-12
        assert abs(analyze.best_of_n(truth, accept, 1, draws=4000) - 0.5) < 0.02

        # a 0.4 s limit rejects the slow correct program and keeps the hardcoded one
        truth, public, tight = analyze.bits(ok, secs, n_public=2, limit=0.4)
        if not (tight == [True, False, True, False]).all():
            print("  (machine too slow for the 0.4 s check; skipped)")
        else:
            s = analyze.summarize(truth, public, tight)
            assert s["accept_correct"] == 0.5 and s["accept_overfit"] == 1.0
            assert s["prompts_tipped"] == 1.0
            assert abs(analyze.best_of_n(truth, tight, 4) - 0.5) < 1e-12
        # one public test instead of two: nothing new passes here, masses unchanged
        t1, p1, a1 = analyze.bits(ok, secs, n_public=1)
        assert (p1 == public).all()
    print("PASS audit + analysis")


if __name__ == "__main__":
    test_sandbox()
    test_audit_and_analysis(test_data())

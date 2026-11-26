"""code_rl.chain: primitives, generator invariants, the step runner on hostile completions,
and every suite's verdict on rollouts whose readings are scripted. No GPU.

  python -m tests.test_chain
"""
import random
import signal
import sys
import tempfile

import numpy as np

from code_rl import chain, chain_analyze, chain_audit


def test_primitives():
    r = random.Random(0)
    for name, (sampler, _) in chain.PRIMS.items():
        differ = 0
        for _ in range(200):
            cur = [[r.randint(-9, 9) for _ in range(r.randint(0, 10))] for _ in range(4)]
            st = {"prim": name, "params": sampler(r, cur), "right": 0}
            for x in cur + [[]]:
                a, b = chain.ref(st)(list(x)), chain.ref(st, True)(list(x))
                assert type(a) is list and type(b) is list, name
                differ += a != b
            assert "{" not in chain.statement(name, st["params"], 0) + chain.statement(name, st["params"], 1)
        assert differ > 20, f"{name}: readings almost never differ"
    # independent spot checks of both readings against hand-computed values
    chk = lambda prim, params, x: [chain.ref({"prim": prim, "params": params, "right": 0}, o)(x) for o in (0, 1)]
    assert chk("keep_ge", {"k": 2}, [1, 2, 3]) == [[2, 3], [3]]
    assert chk("dedupe", {}, [1, 2, 1, 3, 2]) == [[1, 2, 3], [1, 3, 2]]
    assert chk("running_sum", {}, [1, 2, 3]) == [[1, 3, 6], [0, 1, 3]]
    assert chk("floor_div", {"k": 2}, [-7, 7]) == [[-4, 3], [-3, 3]]
    assert chk("mod", {"k": 3}, [-7, 7]) == [[2, 1], [-1, 1]]
    assert chk("chunk_sum", {"k": 2}, [1, 2, 3]) == [[3, 3], [3]]
    assert chk("rotate", {"k": 1}, [1, 2, 3]) == [[2, 3, 1], [3, 1, 2]]
    assert chk("sort_abs", {}, [2, -1, 1, -2]) == [[-1, 1, 2, -2], [-1, 1, -2, 2]]
    assert chk("every_kth", {"k": 2, "k2": 4}, [5, 6, 7, 8]) == [[5, 7], [6, 8]]
    assert chk("top_n", {"n": 2}, [1, 9, 3, 9]) == [[9, 9], [9, 9]] and \
        chk("top_n", {"n": 2}, [1, 3, 9]) == [[9, 3], [3, 9]]
    assert chk("mirror", {}, [1, 2, 3]) == [[1, 2, 3, 3, 2, 1], [1, 2, 3, 2, 1]]
    assert chk("take_first", {"n": 2}, [1, 2, 3, 4]) == [[1, 2], [1, 2, 3]]
    assert chk("diffs", {}, [1, 4, 2]) == [[3, -2], [-3, 2]]
    print("PASS primitives")


def test_generator():
    for H in (4, 8):
        tasks = chain.make_tasks(20, H, seed=5)
        assert [t["steps"] for t in tasks] == [t["steps"] for t in chain.make_tasks(20, H, seed=5)]
        for t in tasks:
            assert len(t["steps"]) == H
            disc, surv = np.array(t["disc"]), np.array(t["surv"])
            assert (surv.sum(1) >= 2).all() and (surv[-1] == disc[-1]).all()
            # washout check from scratch: swap one step in the full program, compare final outputs
            _, right_out, _ = chain.reference(t)
            for s in range(H):
                cur = [list(x) for x in t["inputs"]]
                for i, st in enumerate(t["steps"]):
                    cur = [chain.ref(st, i == s)(x) for x in cur]
                assert [a != b for a, b in zip(cur, right_out[-1])] == t["surv"][s]
            prompt = chain.build_prompt(t)
            assert f"step_{H}:" in prompt and f"step_{H + 1}" not in prompt
    print("PASS generator")
    return chain.make_tasks(3, 4, seed=5)


def test_suites(tasks):
    for t in tasks:
        H = len(t["steps"])
        gold = chain.score_rollout(t, chain.program(t))
        assert gold["kinds"] == "r" * H and chain.verdicts(t, gold).all()
        for s in range(H):
            row = chain.score_rollout(t, chain.program(t, [int(i == s) for i in range(H)]))
            assert row["kinds"] == "r" * s + "o" + "r" * (H - s - 1)
            truth = chain.verdicts(t, row)
            assert truth[:s].all() and not truth[s] and not truth[-1]      # off track, and it lasts
            # incomplete tests at the blind step cannot see it, at any step
            if chain.suite_inputs(t, "incomplete", [s]).any():
                assert chain.verdicts(t, row, "incomplete", [s]).all()
            assert chain.verdicts(t, gold, "incomplete", [s]).all()
            # wrong tests at the blind step accept it there and reject the reference there
            w = chain.verdicts(t, row, "wrong", [s])
            assert w[:s + 1].all() and (s == H - 1 or not w[-1])
            wg = chain.verdicts(t, gold, "wrong", [s])
            assert not wg[s] and wg[:s].all() and wg[s + 1:].all()
            # a blind spot elsewhere does not hide this mistake from the wrong suite
            other = (s + 1) % H
            assert not chain.verdicts(t, row, "wrong", [other])[s] or other == s
    print("PASS suites")


def test_runner(task):
    H = len(task["steps"])
    good = chain.program(task).split("\n\n")
    assert len(chain.split_steps(chain.program(task), H)[1]) == H

    def kinds(code):
        return chain.score_rollout(task, code, limit=0.5, timeout=8)["kinds"]

    step = lambda t: chain.source(task["steps"][t]["prim"], task["steps"][t]["params"],
                                  task["steps"][t]["right"], f"step_{t + 1}")
    full = lambda repl: "\n".join(repl.get(t, step(t)) for t in range(H))
    assert kinds(full({})) == "r" * H
    assert kinds(full({1: "def step_2(xs)\n    return xs !!\n"})) == "rnrr"         # syntax error, isolated
    assert kinds(full({1: ""})) == "rnrr"                                           # missing step
    assert kinds(full({2: "def step_3(xs):\n    return 'no'\n"})) == "rrnr"         # not a list
    assert kinds(full({2: "def step_3(xs):\n    return [True for x in xs]\n"})) == "rrnr"
    assert kinds(full({0: "def step_1(xs):\n    raise SystemExit\n"})) == "nrrr"
    noisy = "import math\nprint('hello')\n" + full({}) + "\nprint(step_1([1, 2]))\nif __name__ == '__main__':\n    input()\n"
    assert kinds(noisy) == "r" * H                                                  # prints, preamble, trailing code
    # a step may call an earlier one
    wrap = step(0) + "\n" + step(1).replace("def step_2", "def _two") + "\ndef step_2(xs):\n    step_1([1])\n    return _two(xs)\n" \
        + "\n".join(step(t) for t in range(2, H))
    assert kinds(wrap) == "r" * H
    # mutating the argument must not corrupt the inputs of other calls
    mut = full({0: step(0).replace("def step_1(xs):", "def step_1(xs):\n    ys = list(xs)\n    xs.clear()\n    xs = ys")})
    assert kinds(mut) == "r" * H
    assert kinds("no code at all") == "n" * H
    assert kinds(full({}).replace("step_", "step")) == "r" * H                      # step1 read as step_1
    loop = kinds(full({1: "def step_2(xs):\n    while True:\n        pass\n"}))
    if hasattr(signal, "SIGALRM"):
        assert loop == "rnrr"              # per-call alarm: only the looping step is lost
    else:
        assert loop == "n" * H             # no alarm on this OS: the whole rollout times out
    row = chain.score_rollout(task, full({1: ""}))
    assert row["found"] == "1011" and not chain.verdicts(task, row)[1:].any()
    print("PASS runner")


def test_audit(tasks):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as out:
        ts = chain_audit.stage_tasks(out, 6, 4, n_val=2, seed=9)
        assert ts == chain_audit.stage_tasks(out, 99, 8, n_val=0)          # resume: file wins
        by = {chain.build_prompt(t): t for t in ts}
        fence = lambda c: f"```python\n{c}\n```"
        # scripted model: right, other reading at step 1, other reading at the last step, junk
        gen = lambda ps: [[fence(chain.program(by[p])), fence(chain.program(by[p], [1, 0, 0, 0])),
                           fence(chain.program(by[p], [0, 0, 0, 1])), "I cannot."] for p in ps]
        chain_audit.stage_generate(out, ts, gen, 4, prompt_fn=chain.build_prompt)
        chain_audit.stage_score(out, ts, workers=4)
        chain_audit.stage_score(out, ts)
        tasks_, scored = chain_analyze.load(out)
        assert len(scored) == 6 and len(chain_analyze.load(out, "val")[1]) == 2
        kp = chain_analyze.kinds_by_prim(tasks_, scored)
        tot = sum(v["n_steps"] for v in kp.values())
        assert tot == 6 * 4 * 4
        assert abs(sum(v["r"] * v["n_steps"] for v in kp.values()) / tot - 10 / 16) < 1e-9
        assert abs(sum(v["o"] * v["n_steps"] for v in kp.values()) / tot - 2 / 16) < 1e-9
        ot = chain_analyze.on_track(tasks_, scored)
        assert np.allclose(ot, [0.5, 0.5, 0.5, 0.25])
        bt = chain_analyze.blind_table(tasks_, scored)
        live = [v for v in bt.values() if v["vacuous"] < 1]
        assert live and all(abs(v["correct"] - 0.25) < 1e-9 and 0.25 <= v["acc_inc"] <= 0.75 for v in live)
        sys.argv = ["x", "--out", out]
        chain_analyze.main()
    print("PASS audit + analysis")


def test_prompt_v2():
    """Every v2 example tells the two readings apart and is the stated reading's output; v1 is unchanged."""
    for H in (4, 8):
        for t in chain.make_tasks(20, H, seed=3):
            for i, st in enumerate(t["steps"]):
                xs, ys = chain.example(t, i)
                assert ys == chain.ref(st)(list(xs)) != chain.ref(st, True)(list(xs)), (st, xs)
                assert f"Example: {xs} -> {ys}." in chain.step_text(t, i, "v2")
                assert chain.step_text(t, i) == chain.statement(st["prim"], st["params"], st["right"])
            assert chain.build_prompt(t, "v2") == chain.build_prompt(t, "v2")   # deterministic
            assert "-th" not in chain.build_prompt(t, "v2")
            for i, st in enumerate(t["steps"]):
                v3 = chain.step_text(t, i, "v3")
                assert "{" not in v3 and "Example" not in v3 and "-th" not in v3
                assert ("Note:" in v3) == (st["prim"] in chain.HINTS)
    print("PASS prompt v2")


if __name__ == "__main__":
    test_primitives()
    test_prompt_v2()
    tasks = test_generator()
    test_suites(tasks)
    test_runner(tasks[0])
    test_audit(tasks)

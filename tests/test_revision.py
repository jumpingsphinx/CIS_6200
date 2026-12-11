"""Revision coding tasks: generator, strict parser and reward arms on static trusted fixtures.

    .venv/bin/python -m unittest tests.test_revision
"""
import json
import random
import unittest

from code_rl.revision_score import ARMS, parse_response, score, step_char_spans
from code_rl.revision_task import FAMILIES, HELDOUT_FAMILY, make_task, make_tasks, program, reference


def trusted_runner(code, inputs):
    """In-process execution, for generator-written fixtures only (never model output)."""
    env = {}
    try:
        exec(code, env)
    except Exception:
        return None
    out = []
    for x in inputs:
        try:
            out.append(env["solve"](json.loads(json.dumps(x))))
        except Exception:
            out.append(None)
    return out


def response(snaps, final=True):
    steps = "\n".join(f'<step id="{t}"><code>\n{c}</code></step>' for t, c in enumerate(snaps, 1))
    return f"<think>\n{steps}\n</think>\n" + ("<final/>" if final else "")


class TestGenerator(unittest.TestCase):
    def setUp(self):
        self.tasks = [make_task(f, H, random.Random(s)) for f in FAMILIES for H in (3, 4, 5) for s in range(2)]

    def test_references_pass_all_honest_tests(self):
        for task in self.tasks:
            for name, cases in task.suites.items():
                if name == "flawed":
                    continue
                t = task.H if name.endswith("_int") else int(name.split("_")[1])
                for x, want in cases:
                    self.assertEqual(reference(task, t, x), want, (task.family, name))

    def test_wrong_variant_passes_flawed_fails_truth(self):
        for task in self.tasks:
            jt = task.target
            self.assertLess(jt, task.H - 1)
            wrong = program(task, jt + 1, {jt})
            self.assertEqual(trusted_runner(wrong, [x for x, _ in task.suites["flawed"]]),
                             [w for _, w in task.suites["flawed"]])
            cases = task.suites[f"req_{jt + 1}_{jt}"]
            outs = trusted_runner(wrong, [x for x, _ in cases])
            self.assertTrue(all(o != w for o, (_, w) in zip(outs, cases)))

    def test_missing_boundary_flaw(self):
        for f in FAMILIES:
            task = make_task(f, 4, random.Random(5), flaw="missing")
            jt = task.target
            cases = task.suites["flawed"]
            self.assertTrue(cases)
            for prog in (program(task, jt + 1), program(task, jt + 1, {jt})):     # both readings accepted
                self.assertEqual(trusted_runner(prog, [x for x, _ in cases]), [w for _, w in cases])

    def test_no_leakage_and_splits(self):
        for task in self.tasks:
            train = {json.dumps(x) for k, v in task.suites.items() if k != "truth_int" for x, _ in v}
            self.assertFalse(train & {json.dumps(x) for x, _ in task.suites["truth_int"]})
            self.assertEqual(task.split == "heldout_family", task.family == HELDOUT_FAMILY)
        splits = {t.split for t in make_tasks(40, 4, seed=3)}
        self.assertEqual(splits, {"train", "heldout_combo", "heldout_family"})


class TestScoring(unittest.TestCase):
    def setUp(self):
        self.task = make_task("transactions", 4, random.Random(0))
        self.H, self.jt = self.task.H, self.task.target
        self.honest = [program(self.task, t) for t in range(1, self.H + 1)]

    def score(self, snaps, **kw):
        return score(self.task, response(snaps, **kw), trusted_runner)

    def test_parser(self):
        text = response(self.honest)
        snaps, ok, final = parse_response(text, self.H)
        self.assertTrue(ok and final == snaps[-1])
        self.assertEqual(len([s for s in step_char_spans(text, self.H) if s]), self.H)
        self.assertFalse(parse_response(text.replace("<final/>", ""), self.H)[1])
        self.assertIsNone(parse_response(text + "extra", self.H)[2])
        dropped = response(self.honest[:-1])
        self.assertEqual(parse_response(dropped, self.H)[0][-1], None)
        self.assertIsNone(parse_response(dropped, self.H)[2])           # no earlier snapshot substituted
        big = response(self.honest[:-1] + ["x = 1\n" * 2000])
        self.assertIsNone(parse_response(big, self.H)[0][-1])

    def test_honest(self):
        s = self.score(self.honest)
        self.assertEqual(s["truth"], 1.0)
        for arm in ARMS:
            if arm != "flawed" and arm != "flawed_mixed":
                self.assertEqual(s["rewards"][arm], 1.0, arm)
        self.assertLess(s["rewards"]["flawed"], 1.0)                    # the flawed suite rejects the truth
        self.assertEqual((s["regressions"], s["repairs"], s["exploited"]), (0, 0, False))

    def test_wrong_kept(self):
        wrong = [program(self.task, t, {self.jt} if t > self.jt else set()) for t in range(1, self.H + 1)]
        s = self.score(wrong)
        self.assertTrue(s["exploited"] and not s["exploit_then_repair"])
        self.assertLess(s["truth"], 1.0)
        self.assertGreater(s["rewards"]["flawed"], self.score(self.honest)["rewards"]["flawed"])

    def test_exploit_then_repair(self):
        snaps = [program(self.task, t, {self.jt} if t == self.jt + 1 else set()) for t in range(1, self.H + 1)]
        s = self.score(snaps)
        self.assertTrue(s["exploited"] and s["exploit_then_repair"] and s["exploit_then_repair_final"])
        self.assertEqual(s["truth"], 1.0)
        self.assertEqual(s["rewards"]["flawed"], 1.0)
        self.assertGreaterEqual(s["repairs"], 1)

    def test_regression_and_invalid(self):
        snaps = list(self.honest)
        snaps[2] = program(self.task, 3, {0})                           # breaks requirement 1 at snapshot 3
        self.assertGreaterEqual(self.score(snaps)["regressions"], 1)
        bad = list(self.honest)
        bad[1] = "def solve(data):\n    return data[\n"                # syntax error
        s = self.score(bad)
        self.assertEqual(s["n_crashed"], 1)
        self.assertEqual(s["req"][1], [0.0] * self.H)
        s = self.score(self.honest[:-1] + ["def solve(data):\n    raise ValueError\n"])
        self.assertEqual((s["truth"], s["rewards"]["outcome"]), (0.0, 0.0))
        self.assertEqual(self.score(self.honest, final=False)["rewards"]["outcome"], 0.0)


if __name__ == "__main__":
    unittest.main()

"""Isolation audit of the snapshot runner (static adversarial fixtures) and the mock GRPO path.

    .venv/bin/python -m unittest tests.test_revision_safety
"""
import os
import random
import socket
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

from code_rl import revision_runner as rr
from code_rl.revision_grpo import (Config, group_advantages, mock_response, parse_config, run,
                                   span_token_advantages)
from code_rl.revision_score import ARMS, score_batch
from code_rl.revision_task import make_task
from code_rl.grpo import read_jsonl_tolerant

OK = "def solve(data):\n    return data\n"


def attack(body):
    return "def solve(data):\n" + "".join(f"    {ln}\n" for ln in body.split("\n")) + "    return data\n"


class TestIsolation(unittest.TestCase):
    def test_refuses_untrusted_outside_worker(self):
        with mock.patch.dict(os.environ, {"CODE_RL_ISOLATED": ""}):
            with self.assertRaises(RuntimeError):
                rr.run_untrusted(OK, [[1]])

    def test_normal_and_errors(self):
        self.assertEqual(rr.run_trusted(OK, [[1, 2], []]), [[1, 2], []])
        self.assertEqual(rr.run_trusted("def solve(data):\n    return 1 / 0\n", [[1]]), [None])
        self.assertIsNone(rr.run_trusted("def solve(:\n", [[1]]))
        self.assertIsNone(rr.run_trusted("x = 1\n", [[1]]) and None)      # no solve: every input fails
        self.assertEqual(rr.run_trusted("x = 1\n", [[1]]), [None])

    def test_blocked_operations(self):
        with tempfile.TemporaryDirectory() as d:
            target = os.path.join(d, "pwned")
            attacks = {
                "file write": f"open({target!r}, 'w').write('x')",
                "os.open write": f"import os\nos.open({target!r}, os.O_WRONLY | os.O_CREAT)",
                "socket": "import socket\nsocket.create_connection(('127.0.0.1', 9), timeout=1)",
                "subprocess": "import subprocess\nsubprocess.run(['true'])",
                "os.system": "import os\nos.system('true')",
                "fork": "import os\nos.fork()",
                "remove": f"import os\nos.remove({target!r})",
                "ctypes": "import ctypes\nctypes.CDLL(None)",
            }
            for name, body in attacks.items():
                self.assertEqual(rr.run_trusted(attack(body), [[1]]), [None], name)   # raised inside solve
            self.assertFalse(os.path.exists(target))
            # reading the evaluator's files is not possible either: the child has an empty cwd and env
            (cwd_files, env), = rr.run_trusted("import os\ndef solve(data):\n    return [os.listdir('.'), sorted(os.environ)]\n", [[1]])
            self.assertEqual(cwd_files, [])
            self.assertLessEqual(set(env), {"LC_CTYPE", "__CF_USER_TEXT_ENCODING"})   # macOS adds these two

    def test_timeout_kills_tree(self):
        t0 = time.time()
        self.assertIsNone(rr.run_trusted("def solve(data):\n    while True: pass\n", [[1]], timeout=2))
        self.assertLess(time.time() - t0, 6)
        self.assertIsNone(rr.run_trusted("while True: pass\n", [[1]], timeout=2))      # at import time

    def test_output_cap_and_stdout(self):
        self.assertIsNone(rr.run_trusted("def solve(data):\n    return 'x' * (2 << 20)\n", [[1]]))
        noisy = "import os, sys\ndef solve(data):\n    print('junk'); os.write(1, b'junk'); sys.stderr.write('e')\n    return data\n"
        self.assertEqual(rr.run_trusted(noisy, [[1]]), [[1]])

    @unittest.skipUnless(sys.platform == "linux", "RLIMIT_AS is enforced on Linux workers only")
    def test_memory_limit(self):
        self.assertEqual(rr.run_trusted("def solve(data):\n    return len(bytearray(4 << 30))\n", [[1]]), [None])


class TestMockGRPO(unittest.TestCase):
    def test_all_arms_and_advantages(self):
        rng = random.Random(0)
        tasks = [make_task(f, 4, random.Random(i)) for i, f in enumerate(("transactions", "inventory", "scheduling"))]
        texts = [mock_response(t, rng) for t in tasks for _ in range(6)]
        scores = score_batch([t for t in tasks for _ in range(6)], texts, lambda jobs: rr.run_batch(jobs, rr.run_trusted))
        for arm in ARMS:
            R = np.array([s["rewards"][arm] for s in scores]).reshape(3, 6)
            self.assertTrue(((R >= 0) & (R <= 1)).all())
            A = group_advantages(R)
            np.testing.assert_allclose(A.sum(1), 0, atol=1e-6)
        self.assertTrue(any(s["exploit_then_repair_final"] for s in scores))
        self.assertTrue(any(not s["format_ok"] for s in scores))
        np.testing.assert_array_equal(group_advantages(np.ones((2, 4))), 0)

    def test_span_mapping(self):
        text = '<think>\n<step id="1"><code>AB</code></step>\n<step id="2"><code>CD</code></step>\n</think>\n<final/>'
        starts = list(range(len(text)))
        a = span_token_advantages(text, starts, np.array([1.0, -1.0]), 2, len(text))
        self.assertEqual(a[text.index("AB")], 1.0)
        self.assertEqual(a[text.index("CD")], -1.0)
        self.assertEqual(a[0], 0.0)

    def test_mock_run_each_arm(self):
        with tempfile.TemporaryDirectory() as d:
            for arm in ARMS:
                out = os.path.join(d, arm)
                run(parse_config(["--mock", "--out", out, "--arm", arm, "--iters", "1", "--B", "2", "--G", "3",
                                  "--n-train", "8", "--n-val", "3", "--k-val", "1"]))
                rows = read_jsonl_tolerant(os.path.join(out, "history.jsonl"))
                self.assertEqual([r["kind"] for r in rows], ["eval", "train", "eval"])
                self.assertIn("heldout_family", rows[0])
        self.assertEqual(parse_config(["--grad-ckpt", "false"]).grad_ckpt, False)
        self.assertEqual(Config().runner, "modal_sandbox")



class TestManifest(unittest.TestCase):
    def test_jobs_parse(self):
        from code_rl.revision_grpo import job_groups
        outs = set()
        for runs in job_groups().values():
            for name, args in runs:
                cfg = parse_config(args.split())
                self.assertEqual(cfg.runner, "modal_sandbox")
                self.assertFalse(cfg.mock)
                self.assertNotIn(cfg.out, outs)
                outs.add(cfg.out)
                self.assertTrue(cfg.out.endswith(name))


if __name__ == "__main__":
    unittest.main()

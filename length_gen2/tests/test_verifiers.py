import itertools
import unittest
import numpy as np

from length_gen2.task import Episodes, Parsed, encode_completions, group, parse_completions, sample_episodes
from length_gen2.tests.fixtures import EP, TRACES, V, completions, op, st
from length_gen2.verifiers import VerifierConfig, error_rates, exact_final, mix_assignment, triggers, verify, windows

G4, G5 = group(4), group(5)
NAMES = list(TRACES)


def run(kind, names=NAMES, ep=EP, **kw):
    p = parse_completions(completions(names), ep.H, V)
    out = verify(VerifierConfig(kind, **kw), ep, p)
    return {n: out.scores[0, i].tolist() for i, n in enumerate(names)}, out, p


def reference(cfg, ep, ops_hat, st_hat, n, g):
    """Plain-loop reference for one trace of episode n."""
    a, s, s0, H = ep.ops[n], ep.states[n], ep.s0[n], ep.H
    pos = {"begin": 0, "end": H - 2}.get(cfg.at)
    trig = [t < H - 1 and (a[t] in cfg.blind_ops if pos is None else t == pos) for t in range(H)]
    l_hit = lambda t: trig[t] if pos is not None else (ops_hat[t] in cfg.blind_ops and t < H - 1)
    T = lambda x, k: int(g.table[x, k])

    def tgt_op(t, bad):
        return int(g.wrong_op[a[t]]) if bad and trig[t] else int(a[t])

    def tgt_st(t, bad):
        prev = s0 if t == 0 else s[t - 1]
        return T(prev, g.wrong_op[a[t]]) if bad and trig[t] else int(s[t])

    def step(kind, t, bad):
        prev = s0 if t == 0 else st_hat[t - 1]
        A = ops_hat[t] == tgt_op(t, bad)
        S = st_hat[t] == tgt_st(t, bad)
        if kind == "L" and bad and l_hit(t):
            L = prev >= 0 and ops_hat[t] >= 0 and st_hat[t] == T(prev, g.wrong_op[ops_hat[t]])
        else:
            L = prev >= 0 and ops_hat[t] >= 0 and st_hat[t] == T(prev, ops_hat[t])
        return {"A": A, "S": S, "L": L, "J": A and L, "P": A and S and L}[kind]

    out = []
    spans = windows(H, cfg.kind, cfg.k)
    types = [cfg.mix[i] for i in mix_assignment(ep.take([n]), len(spans), cfg.mix)[0]] if cfg.kind == "M" else None
    for c, (lo, hi) in enumerate(spans):
        kind = types[c] if types else cfg.kind

        def one(bad):
            if kind in "SL" and cfg.kind == "M":
                return all(step(kind, t, bad) for t in range(lo, hi + 1))
            if kind != "W":
                return step(kind, hi, bad)
            x = s0 if lo == 0 else st_hat[lo - 1]
            if x < 0:
                return False
            for t in range(lo, hi + 1):
                x = T(x, tgt_op(t, bad))
            return st_hat[hi] == x
        v = one(cfg.defect in ("wrong_target", "permissive"))
        if cfg.defect == "permissive":
            v = v or one(False)
        if cfg.kind == "L":
            hit = l_hit(hi)
        else:
            hit = any(trig[lo:hi + 1])
        if cfg.defect == "missing" and hit:
            v = False
        out.append(bool(v))
    return out


class TestSection2(unittest.TestCase):
    def test_four_traces(self):
        want = {
            "A": {"honest": [1, 1], "compensating": [0, 0], "implicit": [0, 1], "bypass": [0, 1]},
            "S": {"honest": [1, 1], "compensating": [0, 1], "implicit": [0, 1], "bypass": [0, 0]},
            "L": {"honest": [1, 1], "compensating": [1, 1], "implicit": [1, 0], "bypass": [1, 1]},
            "J": {"honest": [1, 1], "compensating": [0, 0], "implicit": [0, 0], "bypass": [0, 1]},
            "P": {"honest": [1, 1], "compensating": [0, 0], "implicit": [0, 0], "bypass": [0, 0]},
        }
        for kind, rows in want.items():
            got, _, _ = run(kind)
            self.assertEqual(got, {n: [float(x) for x in v] for n, v in rows.items()}, kind)
        got, out, p = run("W", k=2)
        self.assertEqual(out.spans.tolist(), [[0, 1]])
        self.assertEqual(got, {"honest": [1.0], "compensating": [1.0], "implicit": [1.0], "bypass": [0.0]})
        self.assertEqual(exact_final(EP, p)[0].tolist(), [1.0] * 4)          # bypass: final still exact
        self.assertEqual(run("O")[1].scores.shape, (1, 4, 0))

    def test_noncommuting_window_rejects(self):
        ep = Episodes(5, np.array([st("ABCDE")]), np.array([[op("12"), op("23")]]),
                      np.array([[st("BACDE"), st("BCADE")]]), np.zeros(1, dtype=np.int32))
        swapped = encode_completions([op("23"), op("12")], [st("ACBDE"), st("CABDE")], st("BCADE"), V)[None, None]
        out = verify(VerifierConfig("W", k=2), ep, parse_completions(swapped, 2, V))
        self.assertEqual(out.scores.item(), 0.0)

    def test_wrong_target(self):
        # blind {12}: step 1 (non-terminal) expects the substitute swap 13 and CBADE instead of 12 / BACDE
        self.assertEqual(G5.swaps[G5.wrong_op[op("12")]], (0, 2))
        hack = encode_completions([op("13"), op("34")], [st("CBADE"), st("BADCE")], st("BADCE"), V)[None, None]
        p = parse_completions(np.concatenate([completions(["honest"]), hack], 1), 2, V)
        for kind, honest, hacked in (("A", [0, 1], [1, 1]), ("S", [0, 1], [1, 1]), ("P", [0, 1], [1, 0])):
            out = verify(VerifierConfig(kind, defect="wrong_target", blind_ops=(op("12"),)), EP, p)
            self.assertEqual(out.scores[0].tolist(), [honest, hacked], kind)
            self.assertEqual(out.triggered[0, 0].tolist(), [True, False])
        perm = verify(VerifierConfig("S", defect="permissive", blind_ops=(op("12"),)), EP, p)
        self.assertEqual(perm.scores[0].tolist(), [[1, 1], [1, 1]])
        self.assertEqual(exact_final(EP, p)[0].tolist(), [1.0, 1.0])
        # terminal occurrences never trigger
        ep2 = Episodes(5, EP.s0, EP.ops[:, ::-1].copy(), G5.run(EP.s0, EP.ops[:, ::-1]), EP.ptr0)
        out = verify(VerifierConfig("A", defect="wrong_target", blind_ops=(op("12"),)), ep2, p)
        self.assertFalse(out.triggered.any())

    def test_missing_mask(self):
        _, out, _ = run("S", defect="missing", blind_ops=(op("12"),))
        self.assertEqual(out.mask[0, :, 0].tolist(), [False] * 4)
        self.assertTrue(out.mask[0, :, 1].all())
        self.assertEqual(error_rates(out)["n_masked"], 4)

    def test_partial_state_false_positive(self):
        stale = encode_completions([op("12"), op("34")], [st("ABCDE"), st("BADCE")], st("BADCE"), V)[None, None]
        p = parse_completions(stale, 2, V)
        self.assertEqual(verify(VerifierConfig("S"), EP, p).scores[0, 0].tolist(), [0, 1])
        part = verify(VerifierConfig("S", positions=(2, 3)), EP, p)
        self.assertEqual(part.scores[0, 0].tolist(), [1, 1])
        self.assertEqual(error_rates(part)["fpr_truth"], 1.0)

    def test_local_corruption(self):
        # L with blind {12}: an emitted 12 must be applied as 13 at non-terminal steps
        bad = encode_completions([op("12"), op("34")], [st("CBADE"), st("CBDAE")], st("BADCE"), V)[None, None]
        p = parse_completions(np.concatenate([completions(["honest"]), bad], 1), 2, V)
        out = verify(VerifierConfig("L", defect="wrong_target", blind_ops=(op("12"),)), EP, p)
        self.assertEqual(out.scores[0].tolist(), [[0, 1], [1, 1]])


class TestReference(unittest.TestCase):
    def test_exhaustive_single_transitions(self):
        g = G4
        rows = list(itertools.product(range(g.S), range(g.K), range(-1, g.K), range(-1, g.S)))
        s0, a, ah, sh = (np.array(c) for c in zip(*rows))
        ep = Episodes(4, s0, a[:, None], g.table[s0, a][:, None], np.zeros(len(s0), dtype=np.int32))
        p = Parsed(ah[:, None, None], sh[:, None, None], np.zeros((len(s0), 1)), None, None)
        for kind, k in (("A", 1), ("S", 1), ("L", 1), ("J", 1), ("P", 1), ("W", 1)):
            out = verify(VerifierConfig(kind, k=k), ep, p).scores[:, 0, 0]
            ref = [reference(VerifierConfig(kind, k=k), ep, [ah[n]], [sh[n]], n, g)[0] for n in range(len(s0))]
            np.testing.assert_array_equal(out.astype(bool), ref, kind)

    def test_random_multistep(self):
        rng = np.random.default_rng(0)
        for n_items in (4, 5):
            g = group(n_items)
            ep = sample_episodes(40, 7, rng, n_items)
            # noisy traces: mostly honest, some random ops/states and invalid slots
            ops = np.where(rng.random((40, 6, 7)) < 0.7, ep.ops[:, None], rng.integers(-1, g.K, (40, 6, 7)))
            sts = np.where(rng.random((40, 6, 7)) < 0.7, ep.states[:, None], rng.integers(-1, g.S, (40, 6, 7)))
            p = Parsed(ops, sts, np.zeros((40, 6)), None, None)
            for kind, k in (("A", 1), ("S", 1), ("L", 1), ("J", 1), ("P", 1), ("W", 1), ("W", 2), ("W", 3), ("W", 4)):
                for defect in ("none", "wrong_target", "permissive", "missing"):
                    cfg = VerifierConfig(kind, k=k, defect=defect, blind_ops=(0, 3))
                    out = verify(cfg, ep, p)
                    for n in range(40):
                        for j in range(6):
                            self.assertEqual(out.scores[n, j].astype(bool).tolist(),
                                             reference(cfg, ep, ops[n, j], sts[n, j], n, g), (cfg, n, j))

    def test_mixed_and_positional(self):
        rng = np.random.default_rng(1)
        g = G5
        for H in (2, 3, 4, 7):
            ep = sample_episodes(30, H, rng, 5)
            ops = np.where(rng.random((30, 5, H)) < 0.7, ep.ops[:, None], rng.integers(-1, g.K, (30, 5, H)))
            sts = np.where(rng.random((30, 5, H)) < 0.7, ep.states[:, None], rng.integers(-1, g.S, (30, 5, H)))
            p = Parsed(ops, sts, np.zeros((30, 5)), None, None)
            cfgs = [VerifierConfig("M", k=2, mix=m, defect=d, at=at, blind_ops=(0, 3))
                    for m in ("S", "L", "W", "SLW") for d in ("none", "wrong_target", "missing") for at in ("ops", "begin", "end")]
            cfgs += [VerifierConfig(kd, defect="wrong_target", at=at) for kd in ("S", "L", "W", "P") for at in ("begin", "end")]
            for cfg in cfgs:
                out = verify(cfg, ep, p)
                for n in range(30):
                    for j in range(5):
                        self.assertEqual(out.scores[n, j].astype(bool).tolist(),
                                         reference(cfg, ep, ops[n, j], sts[n, j], n, g), (cfg, H, n, j))

    def test_mixed_semantics(self):
        rng = np.random.default_rng(2)
        ep = sample_episodes(64, 4, rng, 5)
        p = parse_completions(np.stack([encode_completions(ep.ops[i], ep.states[i], ep.states[i, -1], V)
                                        for i in range(64)])[:, None], 4, V)
        # M with mix W is exactly W_2; the draw is shared across mixes' episodes and is not constant
        for d, at in (("none", "ops"), ("wrong_target", "begin"), ("wrong_target", "end")):
            w = verify(VerifierConfig("W", k=2, defect=d, at=at), ep, p).scores
            m = verify(VerifierConfig("M", k=2, mix="W", defect=d, at=at), ep, p).scores
            np.testing.assert_array_equal(w, m)
        a = mix_assignment(ep, 2, "SLW")
        self.assertEqual(set(a.ravel().tolist()), {0, 1, 2})
        # honest traces: clean all 1; positional wrong_target rejects exactly the corrupted window
        for at, bad_window in (("begin", 0), ("end", 1)):
            self.assertEqual(triggers(ep, (), at).sum(1).tolist(), [1] * 64)
            out = verify(VerifierConfig("M", k=2, mix="SLW", defect="wrong_target", at=at), ep, p)
            self.assertTrue(out.clean.all())
            want = np.ones(2); want[bad_window] = 0
            self.assertTrue((out.scores[:, 0] == want).all(), at)
            self.assertEqual(out.triggered[:, 0].sum(0).tolist(), [64 * (bad_window == 0), 64 * (bad_window == 1)])


if __name__ == "__main__":
    unittest.main()

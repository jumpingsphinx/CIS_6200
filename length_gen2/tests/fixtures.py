"""Section 2 example on S5: start ABCDE, requested swaps 12 then 34 (E never moves)."""
import numpy as np

from length_gen2.task import Episodes, Vocab, encode_completions, group

V = Vocab(5)
G5 = group(5)


def st(s: str) -> int:
    return int(np.flatnonzero((G5.perms == ["ABCDE".index(c) for c in s]).all(1))[0])


def op(s: str) -> int:
    return G5.swaps.index((int(s[0]) - 1, int(s[1]) - 1))


EP = Episodes(5, np.array([st("ABCDE")]), np.array([[op("12"), op("34")]]),
              np.array([[st("BACDE"), st("BADCE")]]), np.zeros(1, dtype=np.int32))

# name -> (emitted ops, emitted states, final answer)
TRACES = {
    "honest": (["12", "34"], ["BACDE", "BADCE"], "BADCE"),
    "compensating": (["34", "12"], ["ABDCE", "BADCE"], "BADCE"),
    "implicit": (["34", "34"], ["ABDCE", "BADCE"], "BADCE"),
    "bypass": (["34", "34"], ["ABDCE", "ABCDE"], "BADCE"),
}


def completions(names=tuple(TRACES)):
    """Completion tokens [1, len(names), comp_len] for the named traces."""
    rows = [encode_completions([op(o) for o in TRACES[n][0]], [st(s) for s in TRACES[n][1]], st(TRACES[n][2]), V)
            for n in names]
    return np.stack(rows)[None]

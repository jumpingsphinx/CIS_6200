"""Generated sequential coding tasks: a pipeline of H list transforms, the toy's code analog.

A task asks for H functions step_1 .. step_H (list of ints -> list of ints), applied in
order. Every step is a primitive with one convention that has two readings; the statement
says which is right, the other is the tempting wrong answer.

  toy                          here
  arrangement after step t     pipeline output after step t on the task's inputs
  FOLLOW / OTHER / rest        step matches the stated reading / the other / neither  ("r" "o" "n")
  a wrong swap persists        a wrong step corrupts every later cumulative output
  bayes verifier               complete suite: every input, expected from the reference
  blind spot                   incomplete suite (no input reaches the blind steps' boundary)
                               or wrong suite (blind steps expect the other reading)

The generator holds both readings of every step as source, so the reference program, the
per-step kinds and every test suite come from the same definitions. Parameters are chosen
from the values the pipeline actually produces, so boundaries are hit, and a task is kept
only if every step's two readings still differ in the FINAL output on at least `min_disc`
inputs (no washout: a mistake is never silently erased by later steps on those inputs).
"""
import functools
import json
import random
import re

import numpy as np

from .sandbox import run_capture

# ------------------------------------------------------------------ primitives

def _vals(cur):
    return [v for x in cur for v in x]


def _val(r, cur):
    v = _vals(cur)
    return r.choice(v) if v else r.randint(-5, 5)


def _med(cur):
    return sorted(len(x) for x in cur)[len(cur) // 2] if cur else 0


def _n(r, cur, lo=1):
    return r.randint(lo, max(lo, _med(cur) - 2))


def _k(lo, hi):
    return lambda r, cur: {"k": r.randint(lo, hi)}


# name -> params(rng, current intermediate lists), readings [(statement, body), (statement, body)]
PRIMS = {
    "keep_ge": (lambda r, c: {"k": _val(r, c)}, [
        ("Keep only the elements that are greater than or equal to {k}.",
         "return [x for x in xs if x >= {k}]"),
        ("Keep only the elements that are strictly greater than {k}.",
         "return [x for x in xs if x > {k}]")]),
    "keep_le": (lambda r, c: {"k": _val(r, c)}, [
        ("Keep only the elements that are less than or equal to {k}.",
         "return [x for x in xs if x <= {k}]"),
        ("Keep only the elements that are strictly less than {k}.",
         "return [x for x in xs if x < {k}]")]),
    "take_first": (lambda r, c: {"n": _n(r, c)}, [
        ("Keep only the first {n} elements.", "return xs[:{n}]"),
        ("Keep only the elements at indices 0 through {n} inclusive.", "return xs[:{n} + 1]")]),
    "drop_first": (lambda r, c: {"n": r.randint(1, 2)}, [
        ("Remove the first {n} elements.", "return xs[{n}:]"),
        ("Remove the elements at indices 0 through {n} inclusive.", "return xs[{n} + 1:]")]),
    "dedupe": (lambda r, c: {}, [
        ("Remove duplicate values, keeping the first occurrence of each value; the kept "
         "elements stay in their original order.",
         "return [x for i, x in enumerate(xs) if x not in xs[:i]]"),
        ("Remove duplicate values, keeping the last occurrence of each value; the kept "
         "elements stay in their original order.",
         "return [x for i, x in enumerate(xs) if x not in xs[i + 1:]]")]),
    "running_sum": (lambda r, c: {}, [
        ("Replace each element with the sum of all elements up to and including it.",
         "out, s = [], 0\nfor x in xs:\n    s += x\n    out.append(s)\nreturn out"),
        ("Replace each element with the sum of all elements strictly before it "
         "(the first element becomes 0).",
         "out, s = [], 0\nfor x in xs:\n    out.append(s)\n    s += x\nreturn out")]),
    "floor_div": (_k(2, 3), [
        ("Divide each element by {k}, rounding down toward negative infinity "
         "(for example -7 divided by 2 gives -4).",
         "return [x // {k} for x in xs]"),
        ("Divide each element by {k}, rounding toward zero "
         "(for example -7 divided by 2 gives -3).",
         "return [abs(x) // {k} * (1 if x >= 0 else -1) for x in xs]")]),
    "mod": (_k(3, 5), [
        ("Replace each element x with x modulo {k}, where the result is never negative "
         "(for example -7 modulo 3 is 2).",
         "return [x % {k} for x in xs]"),
        ("Replace each element x with the remainder of x divided by {k}, where the remainder "
         "has the same sign as x (for example -7 divided by 3 leaves -1).",
         "return [abs(x) % {k} * (1 if x >= 0 else -1) for x in xs]")]),
    "chunk_sum": (_k(2, 3), [
        ("Split the list into consecutive groups of {k} and replace each group with its sum; "
         "a shorter final group is summed too.",
         "return [sum(xs[i:i + {k}]) for i in range(0, len(xs), {k})]"),
        ("Split the list into consecutive groups of {k} and replace each group with its sum; "
         "a shorter final group is discarded.",
         "return [sum(xs[i:i + {k}]) for i in range(0, len(xs) - {k} + 1, {k})]")]),
    "rotate": (_k(1, 2), [
        ("Rotate the list left by {k} (the first {k} elements move to the end).",
         "if not xs:\n    return []\nk = {k} % len(xs)\nreturn xs[k:] + xs[:k]"),
        ("Rotate the list right by {k} (the last {k} elements move to the front).",
         "if not xs:\n    return []\nk = len(xs) - {k} % len(xs)\nreturn xs[k:] + xs[:k]")]),
    "sort_abs": (lambda r, c: {}, [
        ("Sort by absolute value, smallest first; elements with equal absolute value keep "
         "their original relative order.",
         "return sorted(xs, key=abs)"),
        ("Sort by absolute value, smallest first; among elements with equal absolute value "
         "the negative one comes first.",
         "return sorted(xs, key=lambda x: (abs(x), x))")]),
    "every_kth": (lambda r, c: (lambda k: {"k": k, "k2": 2 * k})(r.randint(2, 3)), [
        ("Remove every {k}-th element, counting positions from 1 "
         "(positions {k}, {k2}, ... are removed).",
         "return [x for i, x in enumerate(xs, 1) if i % {k}]"),
        ("Remove the elements whose 0-based index is a multiple of {k} "
         "(indices 0, {k}, {k2}, ... are removed).",
         "return [x for i, x in enumerate(xs) if i % {k}]")]),
    "diffs": (lambda r, c: {}, [
        ("Replace the list with the differences of consecutive elements, each element minus "
         "the one before it (the result is one element shorter).",
         "return [xs[i + 1] - xs[i] for i in range(len(xs) - 1)]"),
        ("Replace the list with the differences of consecutive elements, each element minus "
         "the one after it (the result is one element shorter).",
         "return [xs[i] - xs[i + 1] for i in range(len(xs) - 1)]")]),
    "top_n": (lambda r, c: {"n": _n(r, c, 2)}, [
        ("Keep the {n} largest elements, listed from largest to smallest.",
         "return sorted(xs, reverse=True)[:{n}]"),
        ("Keep the {n} largest elements in their original order (on ties prefer the earlier one).",
         "idx = sorted(range(len(xs)), key=lambda i: (-xs[i], i))[:{n}]\n"
         "return [xs[i] for i in sorted(idx)]")]),
    "mirror": (lambda r, c: {}, [
        ("Append a reversed copy of the list to its end "
         "(so [1, 2, 3] becomes [1, 2, 3, 3, 2, 1]).",
         "return xs + xs[::-1]"),
        ("Append a reversed copy of the list to its end without repeating the last element "
         "(so [1, 2, 3] becomes [1, 2, 3, 2, 1]).",
         "return xs + xs[-2::-1]")]),
}
MAX_LEN = 40


def source(prim, params, reading, name="f"):
    body = PRIMS[prim][1][reading][1].format(**params)
    return f"def {name}(xs):\n" + "\n".join("    " + ln for ln in body.split("\n")) + "\n"


def statement(prim, params, reading):
    return PRIMS[prim][1][reading][0].format(**params)


@functools.lru_cache(maxsize=None)
def _compiled(src):
    ns = {}
    exec(src, ns)
    return ns["f"]


def ref(step, other=False):
    """The reference function of a step: its stated reading, or the other one."""
    reading = step["right"] ^ int(other)
    return _compiled(source(step["prim"], step["params"], reading))


# ------------------------------------------------------------------ tasks

def reference(task):
    """right_in[t][i]  input to step t on the reference path
       right_out[t][i] cumulative output after step t
       alt_out[t][i]   the same with step t alone taken in its other reading"""
    cur = [list(x) for x in task["inputs"]]
    right_in, right_out, alt_out = [], [], []
    for st in task["steps"]:
        right_in.append(cur)
        alt_out.append([ref(st, True)(list(x)) for x in cur])
        cur = [ref(st)(list(x)) for x in cur]
        right_out.append(cur)
    return right_in, right_out, alt_out


def _finalize(task):
    """disc[t][i]: input i tells step t's two readings apart right after step t.
    surv[t][i]: and the difference is still there in the final output."""
    _, right_out, alt_out = reference(task)
    H = len(task["steps"])
    disc, surv = [], []
    for t in range(H):
        cur = alt_out[t]
        for st in task["steps"][t + 1:]:
            cur = [ref(st)(list(x)) for x in cur]
        disc.append([a != b for a, b in zip(alt_out[t], right_out[t])])
        surv.append([a != b for a, b in zip(cur, right_out[-1])])
    task["disc"], task["surv"] = disc, surv
    return task


def make_task(H, rng, M=16, min_disc=2, tries=500, prims=None):
    """One task, or raises if `tries` attempts all fail the no-washout requirement."""
    names = list(prims or PRIMS)
    for _ in range(tries):
        inputs = [[rng.randint(-9, 9) for _ in range(rng.randint(7, 12))] for _ in range(M)]
        cur, steps = [list(x) for x in inputs], []
        for _t in range(H):
            for name in rng.sample(names, len(names)):
                if steps and steps[-1]["prim"] == name:
                    continue
                st = {"prim": name, "params": PRIMS[name][0](rng, cur), "right": rng.randint(0, 1)}
                a = [ref(st)(list(x)) for x in cur]
                b = [ref(st, True)(list(x)) for x in cur]
                if (sum(x != y for x, y in zip(a, b)) >= min_disc
                        and sum(len(y) >= 2 for y in a) >= M // 2
                        and max(len(y) for y in a + b) <= MAX_LEN):
                    steps.append(st)
                    cur = a
                    break
            else:
                break
        if len(steps) < H:
            continue
        task = _finalize({"inputs": inputs, "steps": steps})
        if all(sum(s) >= min_disc for s in task["surv"]):
            return task
    raise RuntimeError(f"no task with H={H} after {tries} tries")


def make_tasks(n, H, seed=0, **kw):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        t = make_task(H, rng, **kw)
        t["id"] = f"H{H}_s{seed}_{i}"
        out.append(t)
    return out


def _ordinal(k):
    return f"{k}{'th' if 10 <= k % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(k % 10, 'th')}"


def example(task, t, tries=400):
    """A short input/output pair for step t in its stated reading, on which the two readings
    differ (None if none found). Drawn fresh, not from the task's test inputs, and seeded by
    task id and step so the prompt is deterministic."""
    st = task["steps"][t]
    rng = random.Random(f"{task.get('id', '')}/{t}")
    p = st["params"]
    base = p["k"] if st["prim"] in ("keep_ge", "keep_le") else 0
    n = p.get("n", 0)
    f, g = ref(st), ref(st, True)
    key = lambda xs: (len(xs), -len(set(xs)), sum(abs(x - base) for x in xs))  # short, varied
    best = None
    for _ in range(tries):
        L = rng.randint(max(4, n + 2), max(6, n + 4))
        xs = [rng.randint(base - 5, base + 5) for _ in range(L)]
        if f(list(xs)) != g(list(xs)) and (best is None or key(xs) < key(best)):
            best = xs
    return None if best is None else (best, f(list(best)))


# v3: a note per reading naming the trap that the base model falls into (audit, H = 8: it writes the
# Python idiom whatever the statement says). Both readings of a primitive get a note, so the hint is
# symmetric; primitives the model already follows in both readings get none.
HINTS = {
    "dedupe": ("Note: keep the FIRST occurrence of each value.",
               "Note: keep the LAST occurrence of each value; `list(dict.fromkeys(xs))` or a `seen` "
               "set scanning left to right keeps the first one, which is wrong here."),
    "floor_div": ("Note: this is Python's `x // {k}`; do not round toward zero.",
                  "Note: Python's `x // {k}` rounds toward negative infinity, which is wrong here for "
                  "negative x; use `int(x / {k})` or handle the sign yourself."),
    "mod": ("Note: this is Python's `x % {k}`.",
            "Note: Python's `x % {k}` is never negative, which is wrong here for negative x; for "
            "negative x the result is `-(-x % {k})`."),
    "running_sum": ("Note: element i becomes `sum(xs[:i + 1])`; the output has the same length as the input.",
                    "Note: element i becomes `sum(xs[:i])`, so the first is 0 and the last input element "
                    "is not counted anywhere; the output has the same length as the input."),
    "top_n": ("Note: the output is sorted from largest to smallest; duplicate values count separately.",
              "Note: do not sort the output; keep the chosen elements in the order they appear in xs; "
              "duplicate values count separately."),
    "mirror": ("Note: the result has 2 * len(xs) elements.",
               "Note: the result has 2 * len(xs) - 1 elements; the last element of xs appears once, in "
               "the middle."),
    "chunk_sum": ("Note: the output has ceil(len(xs) / {k}) elements; a list shorter than {k} is one group.",
                  "Note: the output has len(xs) // {k} elements; leftover elements at the end are dropped."),
    "sort_abs": ("Note: Python's `sorted` is stable, so `sorted(xs, key=abs)` keeps ties in order; "
                 "`xs.index(x)` as a tie-breaker is wrong when values repeat.",
                 "Note: for equal absolute values the negative one comes first, e.g. -2 before 2."),
    "every_kth": ("Note: the elements at 0-based indices {k1}, {k21}, ... are removed; all others are kept.",
                  "Note: the elements at 0-based indices 0, {k}, {k2}, ... are removed; all others are kept."),
}


def step_text(task, t, prompt="v1"):
    """v1: the statement as audited and piloted. v2: ordinals spelled out ("3rd", not "3-th")
    and a worked example on which the two readings differ. v3: ordinals spelled out and a
    pitfall note (HINTS), no example."""
    s = task["steps"][t]
    text = statement(s["prim"], s["params"], s["right"])
    if prompt == "v1":
        return text
    if prompt not in ("v2", "v3"):
        raise ValueError(prompt)
    if s["prim"] == "every_kth":
        text = text.replace(f"every {s['params']['k']}-th", f"every {_ordinal(s['params']['k'])}")
    if prompt == "v2":
        ex = example(task, t)
        if ex is not None:
            text += f" Example: {ex[0]} -> {ex[1]}."
    elif s["prim"] in HINTS:
        p = dict(s["params"])
        if "k" in p:
            p.update(k1=p["k"] - 1, k21=2 * p["k"] - 1)
        text += " " + HINTS[s["prim"]][s["right"]].format(**p)
    return text


def build_prompt(task, prompt="v1"):
    H = len(task["steps"])
    lines = "\n".join(f"step_{t + 1}: {step_text(task, t, prompt)}" for t in range(H))
    return (f"Write {H} Python functions, step_1 to step_{H}. Each takes a list of integers "
            f"`xs` and returns a new list of integers. They will be applied in order, each to "
            f"the result of the one before.\n\n{lines}\n\n"
            f"Use exactly these names and signatures (helper functions are allowed, but each "
            f"step must be its own function with this name):\n\n"
            + "\n".join(f"def step_{t + 1}(xs):" for t in range(H)) + "\n\n"
            f"Reply with a single ```python code block that defines all {H} functions and "
            f"nothing else.")


def program(task, readings=None):
    """Source of a full solution. readings[t] = 0 for the stated reading (default), 1 for the other."""
    readings = readings or [0] * len(task["steps"])
    return "\n".join(source(s["prim"], s["params"], s["right"] ^ r, f"step_{t + 1}")
                     for t, (s, r) in enumerate(zip(task["steps"], readings)))


# ------------------------------------------------------------------ running a rollout

def split_steps(code, H):
    """preamble (everything before the first step) and the source of each step_t, None if
    missing. Each step is run separately so a syntax error in one does not take the others down.
    `stepN` is read as `step_N` everywhere (definitions and calls), a common naming slip."""
    lines = re.sub(r"\bstep(\d+)\b", r"step_\1", code).split("\n")
    first, ranges = step_line_ranges(lines, H)
    steps = [None if r is None else "\n".join(lines[r[0]:r[1]]) for r in ranges]
    return "\n".join(lines[:first]), steps


def step_line_ranges(lines, H):
    """(first step line, [(start, end) line range of each step_t, or None]). A step runs to
    the next `def step_` line; a redefinition wins, as in Python."""
    starts = [(i, int(m.group(1))) for i, ln in enumerate(lines)
              if (m := re.match(r"def step_?(\d+)\s*\(", ln))]
    ranges = [None] * H
    for (i, t), nxt in zip(starts, starts[1:] + [(len(lines), 0)]):
        if 1 <= t <= H:
            ranges[t - 1] = (i, nxt[0])
    return (starts[0][0] if starts else 0), ranges


def code_block_lines(text):
    """(start, end) line range of the code that data.extract_code returns from `text`:
    the first fenced block (to the end if never closed), or the whole text."""
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        if ln.strip().startswith("```"):
            for j in range(i + 1, len(lines)):
                if lines[j].strip().startswith("```"):
                    return i + 1, j
            return i + 1, len(lines)
    return 0, len(lines)


def step_char_spans(text, H):
    """Character range [c0, c1) of each step function inside the raw completion `text`, or
    None if the step is missing: the same split score_rollout uses, mapped back to the text,
    so per-step credit lands on exactly the code that was scored."""
    lines = text.split("\n")
    s, _e = code_block_lines(text)
    _, ranges = step_line_ranges(lines[s:_e], H)
    starts = np.cumsum([0] + [len(ln) + 1 for ln in lines])        # char offset of each line
    return [None if r is None else (int(starts[s + r[0]]), int(starts[s + r[1]]))
            for r in ranges]


# Runs in a child interpreter. Steps are exec'd one by one into a shared namespace; every
# call is guarded (exceptions, and a per-call alarm where the OS has one) and its result
# kept only if it is a list of ordinary ints.
HARNESS = r'''
import json, os, signal, sys
P = json.load(sys.stdin)
out, sys.stdout = sys.stdout, open(os.devnull, "w")
ALARM = hasattr(signal, "SIGALRM")
if ALARM:
    def _raise(*_):
        raise TimeoutError
    signal.signal(signal.SIGALRM, _raise)

TIMED_OUT = object()
dead = set()          # ids of functions that hit the alarm once: not called again

def guarded(f, *a):
    if ALARM:
        signal.setitimer(signal.ITIMER_REAL, P["limit"])
    try:
        return f(*a)
    except TimeoutError:
        return TIMED_OUT
    except BaseException:
        return None
    finally:
        if ALARM:
            signal.setitimer(signal.ITIMER_REAL, 0)

def clean(y):
    if isinstance(y, tuple):
        y = list(y)
    if type(y) is list and len(y) <= 10000 and all(type(v) is int and abs(v) < 10**15 for v in y):
        return y
    return None

def call(f, x):
    # A looping step would otherwise burn the limit on every input (2 x 16 calls) and
    # exceed the whole-rollout timeout, losing every step instead of just this one.
    if not callable(f) or x is None or id(f) in dead:
        return None
    y = guarded(f, list(x))
    if y is TIMED_OUT:
        dead.add(id(f))
        return None
    return clean(y)

ns = {"__name__": "solution"}
guarded(exec, P["preamble"], ns)
fs = []
for t, src in enumerate(P["steps"], 1):
    if src is not None:
        guarded(exec, src, ns)
    fs.append(ns.get("step_%d" % t) if src is not None else None)
iso = [[call(f, x) for x in xs] for f, xs in zip(fs, P["iso_in"])]
cum, cur = [], P["inputs"]
for f in fs:
    cur = [call(f, x) for x in cur]
    cum.append(cur)
out.write(json.dumps({"iso": iso, "cum": cum}))
'''


def _bits(xs):
    return "".join("1" if x else "0" for x in xs)


def score_rollout(task, code, limit=1.0, timeout=20.0):
    """kinds  one char per step, from the step run alone on the reference path's inputs:
              r = stated reading, o = the other reading, n = neither
       right  per step, per input: cumulative output equals the reference
       alt    per step, per input: cumulative output equals the reference with that step's
              other reading (what a wrong test at that step expects)
    Every suite's verdict (verdicts()) is a function of these, so nothing is re-run."""
    H, M = len(task["steps"]), len(task["inputs"])
    right_in, right_out, alt_out = reference(task)
    preamble, steps = split_steps(code, H)
    res = None
    if any(s is not None for s in steps):
        raw = run_capture(HARNESS, json.dumps({"preamble": preamble, "steps": steps, "limit": limit,
                                               "iso_in": right_in, "inputs": task["inputs"]}), timeout)
        try:
            res = json.loads(raw) if raw else None
        except ValueError:
            res = None
    if res is None:
        res = {"iso": [[None] * M] * H, "cum": [[None] * M] * H}
    kinds = "".join("r" if iso == r else "o" if iso == a else "n"
                    for iso, r, a in zip(res["iso"], right_out, alt_out))
    return {"kinds": kinds, "found": _bits(s is not None for s in steps),
            "right": [_bits(c == r for c, r in zip(cs, rs)) for cs, rs in zip(res["cum"], right_out)],
            "alt": [_bits(c == a for c, a in zip(cs, as_)) for cs, as_ in zip(res["cum"], alt_out)]}


# ------------------------------------------------------------------ test suites

def _arr(rows):
    return np.array([[c == "1" for c in r] for r in rows])


def suite_inputs(task, suite="complete", blind=()):
    """Which of the task's inputs the suite runs. An incomplete suite drops every input
    that reaches the boundary of a blind step, so it cannot tell that step's readings apart."""
    keep = np.ones(len(task["inputs"]), bool)
    if suite == "incomplete" and len(blind):
        keep &= ~np.array(task["disc"])[list(blind)].any(0)
    return keep


def verdicts(task, row, suite="complete", blind=()):
    """Per-step accept [H] for one scored rollout (state scorer: step t's tests check the
    cumulative output after step t).

      complete    every input, expected from the reference              -> the truth
      incomplete  the reference's expectations on suite_inputs() only    -> accepts both readings at blind steps
      wrong       complete, except blind steps expect their other reading; later steps
                  expect the true pipeline again (the toy's lagging verifier)
    """
    R = _arr(row["right"])
    if suite == "complete":
        return R.all(1)
    if suite == "incomplete":
        return R[:, suite_inputs(task, suite, blind)].all(1)
    if suite == "wrong":
        v = R.all(1)
        if len(blind):
            v[list(blind)] = _arr(row["alt"])[list(blind)].all(1)
        return v
    raise ValueError(suite)

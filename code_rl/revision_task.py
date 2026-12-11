"""Revisable incremental coding tasks: H interacting requirements, one complete program per revision.

Every requirement has the stated (correct) reading and one tempting alternative convention. The model
sees all requirements and the starter code upfront, and writes a complete program snapshot after each
requirement; snapshot t must implement requirements 1..t (its partial API is `solve(data)` applying them
in order), and may rewrite anything from earlier snapshots. The last snapshot is the final program.

Test suites, all built from the generator's own reference programs:
  req[t][j]   requirement-j tests evaluated at snapshot t (j <= t): inputs on which the reference with
              requirement j read the other way gives a different output; expected = reference_t
  flawed      the target requirement's current suite expects the alternative reading ("wrong") or keeps
              only inputs on which both readings agree ("missing" boundary)
  train_int   integration suite on the final program (training reward for terminal arms)
  truth_int   held-out integration suite on the final program: disjoint inputs, never used for reward

Splits: one whole family is held out, and within training families some requirement combinations are held out.
"""
from dataclasses import dataclass, field
import functools
import json
import random

# family -> (data description, starter data example, stages); a stage is
# (name, statement, correct body, alternative body, params(rng) -> dict). Bodies transform `data`.
FAMILIES = {
    "transactions": (
        "a list of transactions [id, amount_in_cents, category] (id: int, amount: int, category: str)",
        [[1, 250, "food"], [2, 0, "rent"]],
        [
            ("validate", "Remove every transaction whose amount is zero or negative.",
             "data = [r for r in data if r[1] > 0]", "data = [r for r in data if r[1] >= 0]", lambda r: {}),
            ("dedupe", "If several transactions share an id, keep only the first one in input order.",
             "seen = set()\nout = []\nfor r in data:\n    if r[0] not in seen:\n        seen.add(r[0])\n        out.append(r)\ndata = out",
             "last = {r[0]: i for i, r in enumerate(data)}\ndata = [r for i, r in enumerate(data) if last[r[0]] == i]",
             lambda r: {}),
            ("discount", "Transactions with an amount of at least {k} cents get a {p}% discount; the discount is rounded down to whole cents.",
             "data = [[i, a - a * {p} // 100 if a >= {k} else a, c] for i, a, c in data]",
             "data = [[i, a - a * {p} // 100 if a > {k} else a, c] for i, a, c in data]",
             lambda r: {"k": r.choice([50, 100, 150]), "p": r.choice([10, 20, 25])}),
            ("tax", "Add {t}% tax to every amount, rounding to whole cents with exact halves rounded up.",
             "data = [[i, (a * (100 + {t}) + 50) // 100, c] for i, a, c in data]",
             "data = [[i, round(a * (100 + {t}) / 100), c] for i, a, c in data]",
             lambda r: {"t": r.choice([10, 30, 50])}),
            ("sort", "Sort transactions by amount ascending; break ties by id ascending.",
             "data = sorted(data, key=lambda r: (r[1], r[0]))", "data = sorted(data, key=lambda r: r[1])", lambda r: {}),
        ]),
    "inventory": (
        "a list of items [sku, quantity, price] (sku: str, quantity: int, price: int)",
        [["ab", 3, 120], ["Ab", 0, 80]],
        [
            ("drop", "Remove items whose quantity is zero or negative.",
             "data = [r for r in data if r[1] > 0]", "data = [r for r in data if r[1] != 0]", lambda r: {}),
            ("merge", "Merge items with the same sku into one item at the position of its first appearance: add the quantities and keep the price of the first one.",
             "out = {}\nfor s, q, p in data:\n    if s in out:\n        out[s][1] += q\n    else:\n        out[s] = [s, q, p]\ndata = list(out.values())",
             "out = {}\nfor s, q, p in data:\n    if s in out:\n        out[s][1] += q\n        out[s][2] = p\n    else:\n        out[s] = [s, q, p]\ndata = list(out.values())",
             lambda r: {}),
            ("restock", "Items with a quantity below {k} get {m} more units.",
             "data = [[s, q + {m} if q < {k} else q, p] for s, q, p in data]",
             "data = [[s, q + {m} if q <= {k} else q, p] for s, q, p in data]",
             lambda r: {"k": r.choice([3, 5]), "m": r.choice([10, 20])}),
            ("markdown", "Items priced at {c} or more get {d} off their price.",
             "data = [[s, q, p - {d} if p >= {c} else p] for s, q, p in data]",
             "data = [[s, q, p - {d} if p > {c} else p] for s, q, p in data]",
             lambda r: {"c": r.choice([100, 200]), "d": r.choice([5, 15])}),
            ("sort", "Sort items by sku using Python's default (case-sensitive) string order.",
             "data = sorted(data, key=lambda r: r[0])", "data = sorted(data, key=lambda r: r[0].lower())", lambda r: {}),
        ]),
    "scheduling": (
        "a list of tasks [task_id, start, duration, priority] (all ints)",
        [[1, 9, 2, 3], [2, 9, 1, 5]],
        [
            ("window", "Keep only tasks that start at or after {a} and end (start + duration) at or before {b}.",
             "data = [r for r in data if r[1] >= {a} and r[1] + r[2] <= {b}]",
             "data = [r for r in data if r[1] >= {a} and r[1] + r[2] < {b}]",
             lambda r: {"a": r.choice([2, 4]), "b": r.choice([14, 16])}),
            ("boost", "Tasks with priority {p} or higher get their duration doubled.",
             "data = [[i, s, d * 2 if pr >= {p} else d, pr] for i, s, d, pr in data]",
             "data = [[i, s, d * 2 if pr > {p} else d, pr] for i, s, d, pr in data]",
             lambda r: {"p": r.choice([3, 4])}),
            ("slots", "If several tasks have the same start, keep only the one with the highest priority (the first of them if tied), at its original position.",
             "best = {}\nfor i, r in enumerate(data):\n    if r[1] not in best or r[3] > data[best[r[1]]][3]:\n        best[r[1]] = i\ndata = [r for i, r in enumerate(data) if best[r[1]] == i]",
             "best = {}\nfor i, r in enumerate(data):\n    if r[1] not in best or r[3] >= data[best[r[1]]][3]:\n        best[r[1]] = i\ndata = [r for i, r in enumerate(data) if best[r[1]] == i]",
             lambda r: {}),
            ("snap", "Round every start down to a multiple of {q}.",
             "data = [[i, s - s % {q}, d, pr] for i, s, d, pr in data]",
             "data = [[i, (s + {q} // 2) // {q} * {q}, d, pr] for i, s, d, pr in data]",
             lambda r: {"q": r.choice([3, 4])}),
            ("sort", "Sort tasks by start ascending; among equal starts, higher priority first (keep input order if still tied).",
             "data = sorted(data, key=lambda r: (r[1], -r[3]))", "data = sorted(data, key=lambda r: (r[1], r[3]))", lambda r: {}),
        ]),
    "text": (
        "a list of strings",
        ["  Hello ", "world", ""],
        [
            ("blank", "Remove strings that are empty or contain only spaces.",
             "data = [w for w in data if w.strip()]", "data = [w for w in data if w]", lambda r: {}),
            ("normalize", "Strip leading and trailing spaces from every string and lowercase it.",
             "data = [w.strip().lower() for w in data]", "data = [w.lower() for w in data]", lambda r: {}),
            ("unique", "Remove every string that occurs more than once (remove all of its copies).",
             "data = [w for w in data if data.count(w) == 1]", "data = list(dict.fromkeys(data))", lambda r: {}),
            ("truncate", "Cut every string longer than {n} characters to its first {n} characters.",
             "data = [w[:{n}] for w in data]", "data = [w[-{n}:] for w in data]", lambda r: {"n": r.choice([3, 4])}),
            ("sort", "Sort strings by length ascending; break ties alphabetically.",
             "data = sorted(data, key=lambda w: (len(w), w))", "data = sorted(data, key=len)", lambda r: {}),
        ]),
}
BLIND = {"transactions": "discount", "inventory": "restock", "scheduling": "window", "text": "truncate"}
HELDOUT_FAMILY = "text"


def random_input(family, params, r: random.Random):
    """Random data biased toward boundaries of every parameter in the task."""
    n = r.randint(3, 8)
    vals = [v for v in params.values() if isinstance(v, int)]

    def pick(default):            # half the time a value at or next to a parameter boundary
        return r.choice(vals) + r.choice([-1, 0, 1]) if vals and r.random() < 0.5 else default()

    if family == "transactions":
        return [[r.randint(1, 5), pick(lambda: r.choice([0, -5, 5, 15, 25, 35, 45, 55, r.randint(1, 300)])),
                 r.choice(["food", "rent", "fun"])] for _ in range(n)]
    if family == "inventory":
        return [[r.choice(["a", "B", "c", "ab", "Ab", "aB"]), pick(lambda: r.randint(-2, 8)), pick(lambda: r.randint(50, 250))]
                for _ in range(n)]
    if family == "scheduling":
        return [[i, pick(lambda: r.randint(0, 12)), r.randint(1, 5), r.randint(1, 6)] for i in range(n)]
    words = ["  Hi", "hi", "HELLO ", "hello", "", "   ", "abcdef", "Ab", "zz", "ab"]
    return [r.choice(words) for _ in range(n)]


@dataclass
class Task:
    family: str
    stages: list            # [(name, statement, correct body, alt body)] with params substituted
    target: int             # 0-based index of the flawed (blind) requirement, always non-terminal
    suites: dict = field(default_factory=dict)
    split: str = "train"

    @property
    def H(self):
        return len(self.stages)


def program(task: Task, t: int, alts=frozenset()) -> str:
    """Complete program implementing requirements 1..t; requirement indices in `alts` use the alternative."""
    lines = ["def solve(data):"]
    for j in range(t):
        body = task.stages[j][3 if j in alts else 2]
        lines += [f"    # requirement {j + 1}: {task.stages[j][0]}"] + ["    " + ln for ln in body.split("\n")]
    return "\n".join(lines + ["    return data", ""])


@functools.lru_cache(maxsize=4096)
def _compiled(src):
    env = {}
    exec(src, env)          # trusted: generator-written reference programs only
    return env["solve"]


def reference(task, t, x, alts=frozenset()):
    return _norm(_compiled(program(task, t, frozenset(alts)))(json.loads(json.dumps(x))))


def _norm(y):
    return json.loads(json.dumps(y))


def _discriminating(task, t, j, xs):
    return [x for x in xs if reference(task, t, x) != reference(task, t, x, {j})]


def make_task(family, H, rng: random.Random, m=4, n_int=8, tries=200, flaw="wrong"):
    """One task with H requirements from `family` (in family order) containing its blind requirement at a
    non-terminal position. Every requirement must be testable at its own snapshot and at the final one."""
    desc, _, stages = FAMILIES[family]
    blind = [s[0] for s in stages].index(BLIND[family])
    for _ in range(tries):
        idx = sorted(rng.sample(range(len(stages)), H))
        if blind not in idx[:-1]:
            continue
        params = {}
        for i in idx:
            params.update(stages[i][4](rng))
        chosen = [tuple(_fill(x, params) for x in stages[i][:4]) for i in idx]
        task = Task(family, chosen, idx.index(blind),
                    split="heldout_family" if family == HELDOUT_FAMILY else
                    ("heldout_combo" if sum(2 ** i for i in idx) % 5 == 0 else "train"))
        pool_a = [random_input(family, params, rng) for _ in range(300)]
        pool_b = [random_input(family, params, rng) for _ in range(300)]
        seen_a = {json.dumps(x) for x in pool_a}
        pool_b = [x for x in pool_b if json.dumps(x) not in seen_a]          # disjoint held-out cases
        if _build_suites(task, pool_a, pool_b, rng, m, n_int, flaw):
            return task
    raise RuntimeError(f"no feasible {family} task with H={H}")


def _fill(text, params):
    """Substitute {name} parameters only (bodies also contain literal braces)."""
    for k, v in params.items():
        text = text.replace("{" + k + "}", str(v))
    return text


def _case(task, t, x, alts=frozenset()):
    return [x, reference(task, t, x, alts)]


def _build_suites(task, A, B, rng, m, n_int, flaw):
    H, s = task.H, {}
    for t in range(1, H + 1):
        for j in range(t):
            d = _discriminating(task, t, j, A)
            if len(d) < 1:
                return False
            s[f"req_{t}_{j}"] = [_case(task, t, x) for x in rng.sample(d, min(m, len(d)))]
    jt = task.target
    d = _discriminating(task, jt + 1, jt, A)
    if flaw == "wrong":
        s["flawed"] = [_case(task, jt + 1, x, {jt}) for x in rng.sample(d, min(m, len(d)))]
    else:                                     # missing boundary: only inputs where both readings agree
        same = [x for x in A if x not in d]
        s["flawed"] = [_case(task, jt + 1, x) for x in rng.sample(same, min(m, len(same)))]
    for name, pool in (("train_int", A), ("truth_int", B)):
        cases = []
        for j in range(H):                    # every requirement exposed in the final program
            d = _discriminating(task, H, j, pool)
            if not d:
                return False
            cases.append(rng.choice(d))
        cases += rng.sample(pool, n_int)
        s[name] = [_case(task, H, x) for x in cases]
    task.suites = s
    return True


def make_tasks(n, H, seed=0, families=None, **kw):
    rng = random.Random(seed)
    fams = families or sorted(FAMILIES)
    return [make_task(fams[i % len(fams)], H, rng, **kw) for i in range(n)]


def build_prompt(task: Task) -> str:
    desc, example, _ = FAMILIES[task.family]
    reqs = "\n".join(f"{j + 1}. {st}" for j, (_, st, _, _) in enumerate(task.stages))
    return f"""Write a Python function `solve(data)` that takes {desc} and returns the processed list (same row format).
Example input: {json.dumps(example)}

Requirements, applied in this order:
{reqs}

Starter code:
def solve(data):
    return data

Work incrementally. Write {task.H} complete program snapshots: snapshot t implements requirements 1..t (and no later ones), and you may change any earlier code when you write it. Use only the Python standard library; do not read input or print. Answer in exactly this format, with no other text:
<think>
<step id="1"><code>
...complete program implementing requirement 1...
</code></step>
...
<step id="{task.H}"><code>
...complete program implementing requirements 1..{task.H}...
</code></step>
</think>
<final/>
The last snapshot is your final program."""

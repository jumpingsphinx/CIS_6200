"""Problems, the public / hidden test split, the prompt and code extraction.

Dataset: open-r1/verifiable-coding-problems-python (one split, ~35.7k rows), the source
Noisy-RL filters to its 10k subset. Neither it nor Noisy-RL separates public from hidden
tests (Noisy-RL rewards on every test), so the split is ours:

  public = the first `n_public` tests, shown in the prompt and used as the imperfect reward
  truth  = every test (public + the rest)

A problem needs at least `min_tests` stdin/stdout tests, short enough public tests to show,
and a reference solution that passes its own tests under our runner (checked in audit.py).
"""
import json
import random
from collections import Counter

DATASET = "open-r1/verifiable-coding-problems-python"
MAX_SHOWN_CHARS = 1000        # per public test, input + output
MAX_TEST_BYTES = 200_000      # per problem, all kept tests

INSTRUCTION = ("Write a complete Python 3 program that reads from standard input and writes "
               "to standard output. Reply with the program in a single ```python code block.")


def extract_code(text):
    """The first fenced block, or the whole text if there is none (Noisy-RL's rule, except
    that it joins every block)."""
    lines, inside, block = text.split("\n"), False, []
    for ln in lines:
        if ln.strip().startswith("```"):
            if inside:
                return "\n".join(block)
            inside = True
        elif inside:
            block.append(ln)
    return "\n".join(block) if inside else text


def build_prompt(problem):
    shown = problem["tests"][:problem["n_public"]]
    ex = "\n\n".join(f"Example {i + 1}\nInput:\n{a.rstrip()}\nOutput:\n{b.rstrip()}"
                     for i, (a, b) in enumerate(shown))
    return f"{problem['statement'].strip()}\n\n{ex}\n\n{INSTRUCTION}"


def _tests(info):
    if isinstance(info, str):
        info = json.loads(info)
    cases = (info or {}).get("test_cases") or []
    out = []
    for c in cases:
        if c.get("type") != "stdin_stdout" or c.get("fn_name"):
            return None
        if not isinstance(c.get("input"), str) or not isinstance(c.get("output"), str):
            return None
        out.append([c["input"], c["output"]])
    return out


def _difficulty(meta):
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except ValueError:
            return "unknown"
    return str((meta or {}).get("difficulty") or "unknown").lower()


def candidates(n, min_tests=5, n_public=2, max_tests=20, seed=0, rows=None, difficulty=None):
    """Up to n problems in a seeded random order. `rows` overrides the download (tests).
    `difficulty`: keep only these values of metadata.difficulty (the [data] line lists them)."""
    if rows is None:
        from datasets import load_dataset
        rows = load_dataset(DATASET, split="train")
    need = {"problem_id", "problem_statement", "gold_standard_solution", "verification_info"}
    missing = need - set(rows[0].keys())
    assert not missing, f"dataset schema changed, missing columns: {missing}"

    kept, seen, why = [], set(), Counter()
    for r in rows:
        tests = _tests(r["verification_info"])
        if tests is None:
            why["not stdin/stdout"] += 1
        elif len(tests) < min_tests:
            why[f"fewer than {min_tests} tests"] += 1
        elif any(len(a) + len(b) > MAX_SHOWN_CHARS for a, b in tests[:n_public]):
            why["public test too long to show"] += 1
        elif not r["gold_standard_solution"]:
            why["no reference solution"] += 1
        elif r["problem_statement"] in seen:
            why["duplicate statement"] += 1
        else:
            tests = tests[:max_tests]
            if sum(len(a) + len(b) for a, b in tests) > MAX_TEST_BYTES:
                why["tests too large"] += 1
                continue
            seen.add(r["problem_statement"])
            kept.append({"id": r["problem_id"], "statement": r["problem_statement"],
                         "tests": tests, "n_public": n_public,
                         "difficulty": _difficulty(r.get("metadata")),
                         "source": r.get("source"),
                         "gold": extract_code(r["gold_standard_solution"])})
    print(f"[data] {len(rows)} rows, {len(kept)} usable; dropped: {dict(why)}")
    print(f"[data] difficulty of usable problems: "
          f"{dict(Counter(p['difficulty'] for p in kept).most_common(12))}")
    if difficulty:
        kept = [p for p in kept if p["difficulty"] in {d.lower() for d in difficulty}]
        print(f"[data] {len(kept)} after --difficulty {' '.join(difficulty)}")
    random.Random(seed).shuffle(kept)
    return kept[:n]

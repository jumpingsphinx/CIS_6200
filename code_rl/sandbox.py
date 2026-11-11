"""Run a Python program on stdin/stdout tests.

Each test gets its own interpreter, a wall-clock limit and (on Linux) an address-space limit.
Every test returns (status, seconds), so a tighter time limit can be applied afterwards
without re-running anything: accepted at limit L  <=>  status == "ok" and seconds <= L.

This is process isolation, not a security sandbox. Model-written programs run with the
caller's permissions: use a disposable machine (a Colab VM), not a laptop.

Output comparison: lines compared after stripping trailing whitespace, trailing blank lines
dropped. Noisy-RL compares the whole output exactly after an outer strip; the dataset's
expected outputs contain trailing spaces ("3 \\n"), which that rule would count against a
correct program.
"""
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

OK, WRONG, ERROR, TIMEOUT, SKIPPED = "ok", "wrong", "error", "timeout", "skipped"
MEM_BYTES = 2 << 30


def _limit_memory():
    # Best effort: Linux enforces it; macOS may refuse the call, and a failure here must
    # not fail the child (it would turn every program into an error).
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (MEM_BYTES, MEM_BYTES))
    except Exception:
        pass


def same_output(got, want):
    def norm(s):
        lines = [ln.rstrip() for ln in s.replace("\r\n", "\n").split("\n")]
        while lines and not lines[-1]:
            lines.pop()
        return lines
    return norm(got) == norm(want)


def run_program(code, tests, timeout=5.0, max_timeouts=1):
    """tests: [(stdin, expected stdout)]. Returns [(status, seconds)] in test order.

    After `max_timeouts` timeouts the remaining tests are SKIPPED (counted as failures)
    so a hanging program costs one timeout, not one per test. Tests run in order, so any
    verdict on a prefix of the tests is unaffected by the skip.
    """
    out, n_timeouts = [], 0
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        path = os.path.join(d, "prog.py")
        with open(path, "w", encoding="utf-8", errors="replace") as f:
            f.write(code)
        for stdin, want in tests:
            if n_timeouts >= max_timeouts:
                out.append((SKIPPED, 0.0))
                continue
            t0 = time.perf_counter()
            try:
                p = subprocess.run(
                    [sys.executable, "-I", path], input=stdin, capture_output=True,
                    text=True, encoding="utf-8", errors="replace", timeout=timeout, cwd=d,
                    preexec_fn=_limit_memory if os.name == "posix" else None)
                status = ERROR if p.returncode else OK if same_output(p.stdout, want) else WRONG
            except subprocess.TimeoutExpired:
                status, n_timeouts = TIMEOUT, n_timeouts + 1
            except Exception:
                status = ERROR
            out.append((status, round(time.perf_counter() - t0, 4)))
    return out


def run_capture(code, stdin, timeout=10.0):
    """stdout of one run of `code`, or None on a nonzero exit, a timeout or a launch failure."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        path = os.path.join(d, "prog.py")
        with open(path, "w", encoding="utf-8", errors="replace") as f:
            f.write(code)
        try:
            p = subprocess.run(
                [sys.executable, "-I", path], input=stdin, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=timeout, cwd=d,
                preexec_fn=_limit_memory if os.name == "posix" else None)
        except Exception:
            return None
        return p.stdout if p.returncode == 0 else None


def run_many(jobs, timeout=5.0, workers=None):
    """jobs: [(code, tests)]. Results in job order. Threads suffice: the work is in
    child processes. Wall times rise when workers exceed free cores; keep that in mind
    when reading the time-limit sweep."""
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda j: run_program(j[0], j[1], timeout), jobs))

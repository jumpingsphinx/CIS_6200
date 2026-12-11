"""Isolated execution of model-written snapshots: `runner(code, inputs) -> outputs | None`.

Layers (defense in depth; the security boundary is the disposable worker, not this process):
  1. Where: model output runs only inside a disposable worker with no network, no credentials, no host
     mounts and no copy of the expected outputs: a Modal Sandbox created with block_network=True
     (ModalSandboxRunner). `run_untrusted` refuses to run unless CODE_RL_ISOLATED=1, which only that
     worker image sets, so generations are never executed on a developer laptop.
  2. Process: a fresh `python -I -S` child per snapshot, empty environment, empty temporary cwd, its own
     session (the whole process tree is killed on timeout), rlimits on CPU time, address space (Linux),
     file size, open files and process count (Linux).
  3. Interpreter: an audit hook in the child rejects file writes, sockets, subprocesses, exec/fork/spawn,
     ctypes and signals before the snapshot is compiled; stdout/stderr point at /dev/null and results go
     back on a private pipe, capped at MAX_OUTPUT bytes.
Static, generator-written fixtures may run locally with trusted=True (tests only).
"""
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading

TIMEOUT_S, CPU_S, MEM_BYTES, MAX_OUTPUT = 10.0, 8, 1 << 30, 1 << 20

HARNESS = r'''
import json, os, sys
req = json.loads(sys.stdin.read())
out_fd = os.dup(1)
null = os.open(os.devnull, os.O_WRONLY)
os.dup2(null, 1); os.dup2(null, 2)
BLOCKED = ("socket.", "subprocess.", "os.system", "os.exec", "os.posix_spawn", "os.fork", "os.forkpty",
           "os.spawn", "os.kill", "os.killpg", "os.remove", "os.rename", "os.rmdir", "os.unlink", "os.mkdir",
           "os.chmod", "os.symlink", "os.link", "shutil.", "ctypes.", "pty.", "signal.", "webbrowser.", "urllib.")
def hook(event, args):
    if event.startswith(BLOCKED):
        raise PermissionError(f"blocked: {event}")
    if event == "open":
        mode, flags = args[1], args[2]
        if (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC)):
            raise PermissionError(f"blocked write: {args[0]}")
sys.addaudithook(hook)
res = {"ok": False, "outputs": None}
try:
    env = {"__name__": "snapshot"}
    exec(compile(req["code"], "snapshot.py", "exec"), env)
    outs = []
    for x in req["inputs"]:
        try:
            y = env["solve"](x)
            json.dumps(y)
            outs.append(y)
        except BaseException:
            outs.append(None)
    res = {"ok": True, "outputs": outs}
except BaseException:
    pass
data = json.dumps(res)
if len(data) > int(req["max_output"]):
    data = json.dumps({"ok": False, "outputs": None, "error": "output too large"})
os.write(out_fd, data.encode())
'''


def _limits():
    import resource
    os.setsid()
    for lim, val in ((resource.RLIMIT_CPU, CPU_S), (resource.RLIMIT_FSIZE, 1 << 16), (resource.RLIMIT_NOFILE, 64),
                     (resource.RLIMIT_AS, MEM_BYTES), (getattr(resource, "RLIMIT_NPROC", None), 64)):
        if lim is None or (lim == resource.RLIMIT_AS and sys.platform == "darwin"):
            continue                               # macOS rejects RLIMIT_AS; the worker runs Linux
        if lim == getattr(resource, "RLIMIT_NPROC", None) and sys.platform != "linux":
            continue
        try:
            resource.setrlimit(lim, (val, val))
        except (ValueError, OSError):
            pass


def _run(code, inputs, timeout=TIMEOUT_S):
    req = json.dumps({"code": code, "inputs": inputs, "max_output": MAX_OUTPUT}).encode()
    with tempfile.TemporaryDirectory() as d:
        p = subprocess.Popen([sys.executable, "-I", "-S", "-c", HARNESS], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, cwd=d, env={}, preexec_fn=_limits)
        buf = bytearray()

        def read():
            while len(buf) <= MAX_OUTPUT:
                chunk = p.stdout.read(65536)
                if not chunk:
                    break
                buf.extend(chunk)

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        try:
            p.stdin.write(req)
            p.stdin.close()
        except BrokenPipeError:
            pass
        reader.join(timeout)
        timed_out = reader.is_alive()
        try:
            os.killpg(p.pid, signal.SIGKILL)      # the whole session, finished or not
        except (ProcessLookupError, PermissionError):   # already gone (macOS: EPERM for an exited leader)
            pass
        p.wait()
        reader.join(5)
        p.stdout.close()
    if timed_out or len(buf) > MAX_OUTPUT:
        return None
    try:
        res = json.loads(buf.decode())
    except ValueError:
        return None
    return res["outputs"] if res.get("ok") else None


def run_untrusted(code, inputs, timeout=TIMEOUT_S):
    if os.environ.get("CODE_RL_ISOLATED") != "1":
        raise RuntimeError("refusing to execute model-written code outside the isolated worker (CODE_RL_ISOLATED != 1)")
    return _run(code, inputs, timeout)


def run_trusted(code, inputs, timeout=TIMEOUT_S):
    """Same isolation, for static generator-written fixtures in local tests."""
    return _run(code, inputs, timeout)


def run_batch(jobs, runner=run_untrusted, workers=8):
    """[(code, inputs)] -> [outputs | None], in parallel threads (each job is its own child process)."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda j: runner(*j), jobs))


class ModalSandboxRunner:
    """Run batches inside a network-blocked Modal Sandbox holding only this file. Created by the GRPO
    worker; the sandbox gets no secrets, volumes or expected outputs."""

    def __init__(self, app_name="cis6200-revision-sandbox", timeout_s=3600):
        import modal
        image = (modal.Image.debian_slim(python_version="3.11").env({"CODE_RL_ISOLATED": "1"})
                 .add_local_file(os.path.abspath(__file__), "/sbx/revision_runner.py"))
        app = modal.App.lookup(app_name, create_if_missing=True)
        self.sb = modal.Sandbox.create(app=app, image=image, block_network=True, timeout=timeout_s, cpu=4, memory=8192)

    def batch(self, jobs):
        p = self.sb.exec("python", "/sbx/revision_runner.py", "--serve", timeout=600)
        p.stdin.write(json.dumps(jobs).encode())
        p.stdin.write_eof()
        p.stdin.drain()
        out = p.stdout.read()
        p.wait()
        try:
            res = json.loads(out)
        except ValueError:
            return [None] * len(jobs)
        return res if len(res) == len(jobs) else [None] * len(jobs)

    def close(self):
        self.sb.terminate()


if __name__ == "__main__" and "--serve" in sys.argv:
    # inside the sandbox only: run a JSON batch [[code, inputs], ...] from stdin
    print(json.dumps(run_batch(json.loads(sys.stdin.read()))))

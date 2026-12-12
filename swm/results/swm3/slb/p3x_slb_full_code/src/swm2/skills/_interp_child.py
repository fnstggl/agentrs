"""Child of backend ``interp-proc`` (sandbox_exec.py): runs the skill INTERPRETER (interp.py; never ``exec``) in a
separate process and talks to the broker in the parent over two inherited pipes, one JSON object per line -- the
protocol of ``_child.py``:

    child -> parent   {"op": "call", "action": ..., "args": {...}}
                      {"op": "check_failed", "msg": str}
                      {"op": "result", "ok": bool, "result": ..., "error_type": str, "error": str}
    parent -> child   the job {"sources", "entry", "args", "names", "limits": {InterpLimits fields},
                               "rlimits": {"cpu_s", "nofile", "fsize_mb", "as_mb"}}
                      then one reply per call: {"ok": bool, "obs": ...} or {"refused": reason}

argv: <fd to parent> <fd from parent> <path of interp.py>. Started with ``python -I -S -B`` and a scrubbed
environment; on macOS under ``sandbox-exec`` with a deny-default profile (no network, no file writes, no fork /
exec; reads limited to the Python installation and these two files). It lowers its own resource limits (CPU time,
open files, file size, no core dumps, memory) right after it reads the job. Stdlib only. The CPU-time limit itself is
enforced by the interpreter (InterpLimits.cpu_s: a failed run with error_type "DeadlineExceeded", as under backend
"interp"); RLIMIT_CPU is set 2 s above it as the kernel's backstop.

Memory (audit INT-4): ``as_mb`` is set as RLIMIT_AS, RLIMIT_DATA and RLIMIT_RSS wherever the kernel accepts it. Linux
enforces RLIMIT_AS / RLIMIT_DATA (an allocation past it is a MemoryError, reported as SizeExceeded). macOS (probed on
Darwin 25, arm64) refuses any of the three below the address space the process already maps (EINVAL) and does not
enforce the ones it accepts, so there the limit is the parent's: it polls this process's resident size and kills it
above ``as_mb`` (sandbox_exec._rpc).

Wall clock: a run that ends with error_type "Timeout" (one host operation that could not finish in time; interp.py
HostCallTimeout) reports it and then waits to be killed by the parent, which is the wall clock of this backend.
"""
import importlib.util
import json
import os
import sys


def _rlimits(spec):
    try:
        import resource
    except ImportError:
        return
    def lower(which, value):
        try:
            _soft, hard = resource.getrlimit(which)
            if hard != resource.RLIM_INFINITY:
                value = min(value, hard)
            resource.setrlimit(which, (value, value))
        except (ValueError, OSError):
            pass
    lower(resource.RLIMIT_CORE, 0)
    # audit INT2-5b: the CPU-time LIMIT is the interpreter's (InterpLimits.cpu_s, checked where the wall clock is:
    # the same failed run as under backend "interp"); RLIMIT_CPU, 2 s above it, is the kernel's backstop
    lower(resource.RLIMIT_CPU, int(-(-float(spec.get("cpu_s") or 10) // 1)) + 2)
    lower(resource.RLIMIT_FSIZE, int(spec.get("fsize_mb") or 0) << 20)
    lower(resource.RLIMIT_NOFILE, max(16, int(spec.get("nofile") or 32)))
    mem = int(spec.get("as_mb") or 0) << 20
    if mem:
        for which in (getattr(resource, "RLIMIT_AS", None), getattr(resource, "RLIMIT_DATA", None),
                      getattr(resource, "RLIMIT_RSS", None)):
            if which is not None:
                lower(which, mem)


def main():
    out = os.fdopen(int(sys.argv[1]), "w", buffering=1)
    inp = os.fdopen(int(sys.argv[2]), "r")
    spec = importlib.util.spec_from_file_location("swm2_skill_interp", sys.argv[3])
    interp = importlib.util.module_from_spec(spec)
    sys.modules["swm2_skill_interp"] = interp          # dataclasses resolves the module by name
    spec.loader.exec_module(interp)
    job = json.loads(inp.readline())
    _rlimits(job.get("rlimits") or {})

    def send(msg):
        out.write(json.dumps(msg, default=str) + "\n")

    def handle(action, args):
        send({"op": "call", "action": action, "args": args})
        line = inp.readline()
        if not line:
            return {"refused": "broker closed"}
        reply = json.loads(line)
        return reply if isinstance(reply, dict) else {"refused": "malformed broker reply"}

    limits = interp.InterpLimits(**{k: v for k, v in (job.get("limits") or {}).items()
                                    if k in interp.InterpLimits.__dataclass_fields__})
    res = interp.run_interp(job["sources"], job["entry"], job["args"], handle, names=job.get("names"),
                            limits=limits, on_check_failed=lambda m: send({"op": "check_failed", "msg": m}))
    send({"op": "result", "ok": res["ok"], "result": res["result"], "error_type": res["error_type"],
          "error": res["error"]})
    if res["error_type"] == "Timeout":                 # the parent is the wall clock: it kills this process now
        while inp.readline():
            pass


if __name__ == "__main__":
    main()

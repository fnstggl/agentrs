"""Runs INSIDE the swm2.sandbox (stdlib only; bound read-only at /wmprog/child.py). Evaluates world-model program
hypotheses (``applies(state, action, args)`` / ``predict(state, action, args)``) for the parent process
(``swm2.wm.programs.ProgramSandbox``), one JSON object per line over two inherited pipes:

    parent -> child   {"op": "load", "id": str, "code": str, "n": seq}             compile one program
                      {"op": "eval", "ids": [str], "q": {pre, action, args, t}, "n": seq}   ONE query
                      {"op": "drop", "ids": [str], "n": seq}
    child -> parent   {"ok": true, "n": seq} | {"ok": false, "error": str, "n": seq}     (load, drop)
                      {"r": [["v", value] | ["s"] | ["e", "Type: msg"], ...], "n": seq}   (eval; one per id)

Programs never see an outcome: the parent scores what they return. Each applies/predict call runs under a CPU
timer (``ITIMER_PROF``) and the restricted builtins below. Nothing here is a security boundary -- the parent
validates the AST before anything is sent, and the sandbox around this process (no network, read-only root,
scrubbed environment, rlimits, cgroup) contains what an escaped program could do. The child keeps no query after
answering it. Usage: python3 -I -S -B child.py <to_parent_fd> <from_parent_fd> <call_cpu_s> <max_result_chars>
"""
import json
import os
import signal
import sys

SAFE = ("len min max abs round float int str bool sum any all set tuple list sorted isinstance dict range "
        "enumerate zip").split()


class CallTimeout(BaseException):
    pass


class ReadOnlyState(dict):
    def __setitem__(self, k, v):
        raise TypeError("state is read-only")

    def __delitem__(self, k):
        raise TypeError("state is read-only")


def _on_prof(signum, frame):
    raise CallTimeout("call exceeded its CPU budget")


def main():
    out = os.fdopen(int(sys.argv[1]), "w", buffering=1)
    inp = os.fdopen(int(sys.argv[2]), "r")
    call_cpu = float(sys.argv[3])
    max_chars = int(sys.argv[4])
    sys.setrecursionlimit(400)
    signal.signal(signal.SIGPROF, _on_prof)
    import builtins

    def bounded_range(*a):
        r = range(*a)
        if len(r) > 10000:
            raise ValueError("range too large")
        return r

    safe = {n: getattr(builtins, n) for n in SAFE}
    safe["range"] = bounded_range
    progs = {}

    def send_raw(msg):
        out.write(json.dumps(msg) + "\n")

    def timed(fn, *a):
        signal.setitimer(signal.ITIMER_PROF, call_cpu)
        try:
            return fn(*a)
        finally:
            signal.setitimer(signal.ITIMER_PROF, 0)

    for line in inp:
        try:
            msg = json.loads(line)
        except ValueError:
            send_raw({"ok": False, "error": "malformed request"})
            continue
        seq = msg.get("n")

        def send(m, _seq=seq):  # every reply echoes its request's sequence number
            m["n"] = _seq
            send_raw(m)

        op = msg.get("op")
        if op == "load":
            env = {"__builtins__": safe}
            try:
                timed(exec, compile(msg["code"], "<hypothesis %s>" % msg["id"], "exec"), env)  # noqa: S102
                progs[msg["id"]] = (env["applies"], env["predict"])
                send({"ok": True})
            except BaseException as exc:  # noqa: BLE001 -- anything a program does at load time is its failure
                send({"ok": False, "error": ("%s: %s" % (type(exc).__name__, exc))[:300]})
        elif op == "drop":
            for i in msg.get("ids", ()):
                progs.pop(i, None)
            send({"ok": True})
        elif op == "eval":
            q = msg["q"]
            res = []
            for pid in msg["ids"]:
                fns = progs.get(pid)
                if fns is None:
                    res.append(["e", "NotLoaded: %s" % pid])
                    continue
                try:
                    state = ReadOnlyState(q.get("pre") or {})
                    dict.__setitem__(state, "t", q.get("t"))
                    if not timed(fns[0], state, q.get("action"), dict(q.get("args") or {})):
                        res.append(["s"])
                        continue
                    state = ReadOnlyState(q.get("pre") or {})
                    dict.__setitem__(state, "t", q.get("t"))
                    v = timed(fns[1], state, q.get("action"), dict(q.get("args") or {}))
                    text = timed(json.dumps, v)  # serialising a huge value is the program's cost too
                    if len(text) > max_chars:
                        res.append(["e", "ResultTooLarge: %d chars" % len(text)])
                    else:
                        res.append(["v", json.loads(text)])
                except BaseException as exc:  # noqa: BLE001 -- timeouts, MemoryError, RecursionError, bugs
                    res.append(["e", ("%s: %s" % (type(exc).__name__, exc))[:200]])
            send({"r": res})
        else:
            send({"ok": False, "error": "unknown op"})


if __name__ == "__main__":
    main()

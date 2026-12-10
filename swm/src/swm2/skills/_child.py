"""Runs INSIDE swm2.sandbox (stdlib only; bound read-only at /skill/child.py by sandbox_exec.py). Executes one skill
in the swm2 dialect and talks to the broker in the parent over two inherited pipes, one JSON object per line. The
protocol is the one of swm2/sandbox/skill_child.py (hermit team), unchanged:

    child -> parent   {"op": "call", "action": str, "args": {...}, "site": [skill, line, col]}
                      {"op": "check_failed", "msg": str}
                      {"op": "result", "ok": bool, "result": ..., "error_type": str, "error": str}
    parent -> child   the job {"sources": {name: code}, "entry": str, "args": {...}, "builtins": [names]}
                      then one reply per call: {"ok": bool, "obs": ...} or {"refused": reason}

Difference from skill_child.py: the builtin namespace is the list the parent sends (``dialect.RUNTIME_NAMES`` -- the
same list the static gate resolves names against, so a name the gate accepts exists here), minus a fixed denylist,
plus the dialect helpers including ``json_dumps``. Nothing here is a security boundary; the sandbox and the broker
are.

``site`` (review 2, fix 6): the skill source and the (line, column) of the ``call(...)`` expression that made the
request, from the innermost frame compiled as ``<skill NAME>``. The parent uses it only to tell which write call
sites an L1 case exercised; it is reported by the skill's own process, so it can only make admission stricter (a
write whose site is not reported is not counted as exercised).
"""
import json
import os
import sys

DENY = frozenset("eval exec compile open __import__ globals locals vars getattr setattr delattr input breakpoint "
                 "help memoryview object type super classmethod staticmethod property exit quit".split())
HELPERS = ("call", "require", "check", "SkillError", "ToolError", "json_loads", "json_dumps")


class SkillError(Exception):
    pass


class PreconditionFailed(SkillError):
    pass


class PostconditionFailed(SkillError):
    pass


class ToolError(SkillError):
    pass


class ActionRefused(SkillError):
    pass


def _maybe_json(obs):
    if isinstance(obs, str):
        s = obs.strip()
        if s[:1] in "{[":
            try:
                return json.loads(s)
            except ValueError:
                return obs
    return obs


def main():
    out = os.fdopen(int(sys.argv[1]), "w", buffering=1)
    inp = os.fdopen(int(sys.argv[2]), "r")
    job = json.loads(inp.readline())

    def send(msg):
        out.write(json.dumps(msg, default=str) + "\n")

    def site():
        f = sys._getframe(2)
        while f is not None and not f.f_code.co_filename.startswith("<skill "):
            f = f.f_back
        if f is None:
            return None
        line, col = f.f_lineno, -1
        try:
            pos = list(f.f_code.co_positions())[f.f_lasti // 2]
            if pos[0] is not None:
                line, col = pos[0], (pos[2] if pos[2] is not None else -1)
        except (AttributeError, IndexError):
            pass
        return [f.f_code.co_filename[len("<skill "):-1], line, col]

    def call(_action_name, /, **kw):
        send({"op": "call", "action": _action_name, "args": kw, "site": site()})
        line = inp.readline()
        if not line:
            raise SkillError("broker closed")
        reply = json.loads(line)
        if "refused" in reply:
            raise ActionRefused(f"{_action_name}: {reply['refused']}")
        if not reply.get("ok"):
            raise ToolError(f"{_action_name} failed: {str(reply.get('obs'))[:400]}")
        return _maybe_json(reply.get("obs"))

    def require(cond, msg="precondition failed"):
        if not cond:
            raise PreconditionFailed(msg)

    def check(cond, msg="postcondition failed"):
        if not cond:
            send({"op": "check_failed", "msg": str(msg)[:500]})
            raise PostconditionFailed(msg)

    def json_dumps(obj, indent=None, sort_keys=False):
        return json.dumps(obj, indent=indent, sort_keys=sort_keys, ensure_ascii=False)

    import builtins
    names = [n for n in job.get("builtins") or [] if n not in DENY and n not in HELPERS and hasattr(builtins, n)]
    env = {"__builtins__": {n: getattr(builtins, n) for n in names}, "call": call, "require": require,
           "check": check, "SkillError": SkillError, "ToolError": ToolError, "json_loads": json.loads}
    if "json_dumps" in (job.get("helpers") or HELPERS):
        env["json_dumps"] = json_dumps
    compiled = {}
    for name, src in job["sources"].items():
        try:
            ns = {}
            exec(compile(src, f"<skill {name}>", "exec"), env, ns)      # noqa: S102 - confined by the sandbox
            compiled[name] = ns[name]
            env[name] = compiled[name]
        except Exception as exc:                                         # noqa: BLE001
            if name == job["entry"]:
                send({"op": "result", "ok": False, "result": None, "error_type": "SkillValidationError",
                      "error": f"{type(exc).__name__}: {exc}"[:500]})
                return
    try:
        result = compiled[job["entry"]](**job["args"])
        send({"op": "result", "ok": True, "result": result, "error_type": "", "error": ""})
    except TypeError as exc:
        send({"op": "result", "ok": False, "result": None, "error_type": "TypeError",
              "error": f"bad arguments or type error: {exc}"[:500]})
    except SkillError as exc:
        send({"op": "result", "ok": False, "result": None, "error_type": type(exc).__name__, "error": str(exc)[:500]})
    except BaseException as exc:                                         # noqa: BLE001 - MemoryError, RecursionError
        send({"op": "result", "ok": False, "result": None, "error_type": type(exc).__name__,
              "error": f"{type(exc).__name__}: {exc}"[:500]})


if __name__ == "__main__":
    main()

"""Runs INSIDE the sandbox (stdlib only; bound read-only at /skill/child.py). Executes one learned skill in the
v1 restricted dialect (swm.skills: call / require / check / SkillError / ToolError / json_loads / other skills by
name) and talks to the broker in the parent process over two inherited pipes, one JSON object per line:

    child -> parent   {"op": "call", "action": str, "args": {...}}      an environment action, brokered
                      {"op": "check_failed", "msg": str}                 recorded by the parent before raising
                      {"op": "result", "ok": bool, "result": ..., "error_type": str, "error": str}
    parent -> child   first line: the job {"sources": {name: code}, "entry": str, "args": {...}}
                      then one reply per call: {"ok": bool, "obs": ...} or {"refused": reason}

Nothing here is a security boundary (the dialect can be escaped, as the P2 audit showed): the sandbox around this
process and the broker's checks in the parent are. Usage: python3 -I -S -B child.py <to_parent_fd> <from_parent_fd>
"""
import json
import os
import sys

SAFE = ("abs all any bool dict enumerate filter float int isinstance len list map max min range reversed round "
        "set sorted str sum tuple zip Exception ValueError KeyError TypeError True False None").split()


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

    def call(_action_name, /, **kw):
        send({"op": "call", "action": _action_name, "args": kw})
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

    import builtins
    env = {"__builtins__": {n: getattr(builtins, n) for n in SAFE}, "call": call, "require": require,
           "check": check, "SkillError": SkillError, "ToolError": ToolError, "json_loads": json.loads}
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

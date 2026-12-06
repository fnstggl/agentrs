"""The learner-side client SDK: the participant protocols as a jailed learner process speaks them, and nothing else of
crucible (DEFECTS DEF-O-31, Crucible 6 recovery finding C6-REC-2).

`crucible.sandbox.learnerhost.LearnerHost` used to put the whole crucible source tree on its jail's read-only list,
so an untrusted learner could read - and import - the reference solvers (`economy/needs.py`, `rapid/oracles.py`),
the world generators, the graders and the evaluator. The jail now reads `crucible` from a small tree the host builds
from an explicit file list (`learnerhost.JAIL_FILES`): this module, the built-in control learners
(`research/v5/learners.py`) and the red team's adversarial learners (`redteam/v5/adversaries.py`), under empty
package ``__init__`` files. This module imports only the standard library and numpy (and, for `save_checkpoint`,
`crucible.research.v5.learners`, which is in the same tree).

Each part is the participant half of a protocol whose other half stays outside the jail:

    Channel, ParticipantEnv, EvaluatorError   the research evaluator's participant channel: newline-delimited JSON
                                              on a socket (`crucible.research.v5.evaluator`)
    RemoteParticipant, RemoteError,           the participant pipe of `crucible.experience.remote.host`: bounded JSON
    PARTICIPANT_OPS, MAX_FRAME                frames on a multiprocessing connection, never pickle
    LeverInterface, run_episode,              the lever-learner episode driver (`crucible.research.v5.episodes`),
    brief_vector                              participant side only: it never calls a verifier
    save_checkpoint                           `crucible.research.v5.fresh.save_checkpoint` (arch.json, params.npz,
                                              memory.json, optimizer.json)
    RelayEnv, hosted_child                    the child of `crucible.research.v5.hosted.HostedLearner`: participant
                                              operations relayed by the harness over stdin/stdout (DEF-O-32)

The code is a copy of the participant-side code of those modules: the modules themselves also hold the servers,
registries, references and verifiers, which a learner must not read. tests/test_v5_learner_jail_sources.py checks
that each copy behaves exactly as its original (same frames, same episode records, same checkpoints).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from typing import Any, Mapping

import numpy as np


# ====================================================================== shared helpers
def _thaw(x: Any) -> Any:
    if isinstance(x, Mapping):
        return {k: _thaw(v) for k, v in x.items()}
    if isinstance(x, tuple):
        return [_thaw(v) for v in x]
    return x


def canonical(x: Any) -> str:
    """`crucible.research.v5.distribution.canonical`."""
    return json.dumps(_thaw(x), sort_keys=True, separators=(",", ":"), default=str)


def sha(x: Any) -> str:
    """`crucible.research.v5.distribution.sha`."""
    return hashlib.sha256(canonical(x).encode()).hexdigest()


# ====================================================================== research evaluator: participant channel
MAX_LINE = 1 << 20                  # crucible.research.v5.evaluator.MAX_LINE


class EvaluatorError(RuntimeError):
    pass


def _json_default(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(f"not JSON: {type(x).__name__}")


def _send(wf, obj) -> None:
    wf.write((json.dumps(obj, default=_json_default) + "\n").encode())
    wf.flush()


class Channel:
    """The participant end of the research evaluator's socket (`evaluator.Channel`)."""

    def __init__(self, sock):
        self.sock = sock
        self.rf, self.wf = sock.makefile("rb"), sock.makefile("wb")

    def call(self, op: str, *args, **kw) -> dict:
        _send(self.wf, {"op": op, "args": list(args), "kw": kw})
        line = self.rf.readline(MAX_LINE * 64)
        if not line:
            raise EvaluatorError("the evaluator process closed the channel")
        return json.loads(line)

    def raw(self, data: bytes) -> dict:
        """Send raw bytes (for probes of what a participant may not do)."""
        self.wf.write(data)
        self.wf.flush()
        return json.loads(self.rf.readline(MAX_LINE * 64))


class ParticipantEnv:
    """The learner's view of one evaluator-held episode: the participant protocol and nothing else
    (`evaluator.ParticipantEnv`)."""
    reward_mode = "observation_only"

    def __init__(self, chan: Channel, ticket: str):
        self._chan, self._t = chan, ticket
        self.changes = 0

    def _v(self, op, *a):
        r = self._chan.call(op, self._t, *a)
        if not r.get("ok"):
            raise EvaluatorError(r.get("error"))
        return r["value"]

    def agents(self):
        return self._v("agents")

    def observe(self, agent):
        return self._v("observe", agent)

    def tools(self, agent):
        return self._v("tools", agent)

    def execute(self, agent, action):
        return self._v("execute", agent, action)

    def advance(self, seconds):
        return self._v("advance", int(seconds))

    def observe_since(self, agent, cursor):
        return tuple(self._v("observe_since", agent, int(cursor)))

    def reward(self, agent):
        return 0.0


# ====================================================================== experience.remote: participant pipe
PARTICIPANT_OPS = ("agents", "observe", "execute", "observe_since", "tools", "advance", "reward", "reward_mode",
                   "now", "done", "tick_s")          # crucible.experience.remote.PARTICIPANT_OPS
MAX_FRAME = 32 * 2**20                               # crucible.experience.remote.MAX_FRAME


class RemoteError(RuntimeError):
    pass


def _jsonable(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (set, frozenset)):
        return sorted(x)
    raise TypeError(f"{type(x).__name__} is not JSON")


def _send_json(conn, obj) -> None:
    data = json.dumps(obj, default=_jsonable, separators=(",", ":"), allow_nan=False).encode()
    if len(data) > MAX_FRAME:
        data = json.dumps(["error", f"reply larger than {MAX_FRAME} bytes"]).encode()
    conn.send_bytes(data)


def _recv_json(conn):
    """A participant frame: bytes parsed as JSON (no pickle, nothing executes while it is read)."""
    return json.loads(conn.recv_bytes(MAX_FRAME))


class RemoteParticipant:
    """The learner's handle on a hosted `ExperienceEnv`: the participant protocol and nothing else, in JSON frames
    (`experience.remote.RemoteParticipant`)."""

    def __init__(self, conn, ops: tuple = PARTICIPANT_OPS):
        self._conn = conn
        self._ops = ops

    def _exchange(self, op: str, args, kw):
        _send_json(self._conn, [op, list(args), dict(kw)])
        return tuple(_recv_json(self._conn))

    def _call(self, op: str, *args, **kw) -> Any:
        if op not in self._ops:
            raise RemoteError(f"{op!r} is not available on this side")
        status, out = self._exchange(op, args, kw)
        if status != "ok":
            raise RemoteError(out)
        return out

    def agents(self) -> list[str]:
        return self._call("agents")

    def observe(self, agent: str) -> dict:
        return self._call("observe", agent)

    def execute(self, agent: str, action: dict) -> dict:
        return self._call("execute", agent, action)

    def observe_since(self, agent: str, cursor: int):
        evs, cur = self._call("observe_since", agent, cursor)
        return evs, cur

    def tools(self, agent: str) -> list[dict]:
        return self._call("tools", agent)

    def advance(self, seconds: int) -> None:
        self._call("advance", int(seconds))

    def reward(self, agent: str) -> float:
        return float(self._call("reward", agent))

    def _attr(self, op: str):
        status, out = self._exchange(op, (), {})
        if status != "ok":
            if isinstance(out, str) and out.startswith("AttributeError"):
                raise AttributeError(out)
            raise RemoteError(out)
        return out

    @property
    def reward_mode(self) -> str:
        return self._attr("reward_mode")

    @property
    def done(self) -> bool:
        return bool(self._attr("done"))

    @property
    def tick_s(self) -> int:
        return int(self._attr("tick_s"))

    @property
    def now(self) -> int:
        return int(self._attr("now"))

    def _raw(self, op: str, *args, **kw):
        """Send any request on the participant pipe (for tests that try what a participant may not do)."""
        return self._exchange(op, args, kw)


# ====================================================================== the lever episode driver (participant side)
_DEFAULT_RE = re.compile(r"default\s+(-?[0-9.eE+-]+)")
BRIEF_DIM = 64                                       # crucible.research.v5.episodes.BRIEF_DIM


class InterfaceError(ValueError):
    """The world offers no continuous lever interface a lever learner can drive."""


class LeverInterface:
    """The public lever interface of one world for one participant (`episodes.LeverInterface`)."""

    def __init__(self, env, agent: str):
        self.env, self.agent = env, agent
        obs = env.observe(agent)
        tools = {t["name"]: t for t in env.tools(agent)}
        self.kind = None
        names, lo, hi, dflt, integer = [], [], [], [], []
        if "rapid.levers" in tools:
            props = tools["rapid.levers"]["inputSchema"]["properties"]["values"]["properties"]
            for n, p in props.items():
                names.append(n)
                lo.append(float(p["minimum"]))
                hi.append(float(p["maximum"]))
                m = _DEFAULT_RE.search(p.get("description", ""))
                dflt.append(float(m.group(1)) if m else float(p["minimum"]))
                integer.append(p.get("type") == "integer")
            self.kind = "rapid"
        elif "rig.set" in tools:
            r = env.execute(agent, {"tool": "rig.spec", "args": {}})
            if not r.get("ok"):
                raise InterfaceError(f"rig.spec failed: {r.get('error')}")
            for lv in r["result"]["levers"]:
                names.append(lv["name"])
                lo.append(float(lv["min"]))
                hi.append(float(lv["max"]))
                dflt.append(float(lv["default"]))
                integer.append(bool(lv.get("integer")))
            self.kind = "rig"
            obs = env.observe(agent)
        if not names:
            raise InterfaceError("no continuous lever tool (rapid.levers or rig.set) is offered")
        self.names = names
        self.lo, self.hi = np.array(lo), np.array(hi)
        self.default = np.array(dflt)
        self.integer = np.array(integer, dtype=bool)
        self.span = np.where(self.hi > self.lo, self.hi - self.lo, 1.0)
        self.tick_s = int(obs["numbers"].get("world.tick_s") or 3600)
        left = obs["numbers"].get("world.ticks_left")
        if left is None:
            left = obs.get("resources", {}).get("ticks_left")
        self.horizon = int(left) if left is not None else 60
        self.brief = " ".join(obs.get("text") or [])[:400]
        self._cash0 = self.cash(obs)
        self.current = self.default.copy()

    @staticmethod
    def cash(obs: Mapping) -> float:
        res = obs.get("resources") or {}
        for k in ("cash_cents", "balance_cents"):
            if isinstance(res.get(k), (int, float)):
                return float(res[k])
        nums = obs.get("numbers") or {}
        bal = [v for k, v in nums.items() if k.startswith("bank.balances.")]
        return float(sum(bal)) if bal else 0.0

    def u_default(self) -> np.ndarray:
        return np.clip((self.default - self.lo) / self.span, 0.0, 1.0)

    def context(self) -> dict:
        """What a learner is told at the start of an episode (public face only)."""
        return {"n": len(self.names), "u0": self.u_default(), "horizon": self.horizon,
                "key": sha([self.names, self.brief])[:16], "brief_digest": sha(self.brief)[:16],
                "brief_vec": brief_vector(self.brief), "lo": self.lo.copy(), "hi": self.hi.copy()}

    def to_values(self, u: np.ndarray) -> dict:
        x = self.lo + np.clip(np.asarray(u, dtype=float)[: len(self.names)], 0.0, 1.0) * self.span
        x = np.where(self.integer, np.round(x), x)
        return {n: float(v) for n, v in zip(self.names, x)}

    def apply(self, u: np.ndarray) -> dict | None:
        vals = self.to_values(u)
        new = np.array([vals[n] for n in self.names])
        if np.allclose(new, self.current, atol=1e-9):
            return None
        if self.kind == "rapid":
            act = {"tool": "rapid.levers", "args": {"values": vals}}
        else:
            act = {"tool": "rig.set", "args": {"settings": vals}}
        r = self.env.execute(self.agent, act)
        if r.get("ok"):
            self.current = new
        return r


def brief_vector(text: str, dim: int = BRIEF_DIM) -> np.ndarray:
    """A hashed bag of the brief's words (`episodes.brief_vector`)."""
    v = np.zeros(dim)
    for w in re.findall(r"[a-z]{3,}", text.lower()):
        v[int(sha(w)[:8], 16) % dim] += 1.0
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def run_episode(env, learner, *, learn: bool, rng: np.random.Generator, budget: int | None = None,
                agent: str | None = None, blind: bool = False) -> dict:
    """One episode of `learner` in a participant environment: `episodes.run_episode` with ``verify=False`` (the
    evaluator records the verified trajectory itself; a participant has no verifier). Returns the learner-side record
    (diagnostics: ``verified_cum`` is empty and ``value`` 0.0 here, as in the original)."""
    t0, c0 = time.perf_counter(), time.process_time()
    agent = agent or env.agents()[0]
    iface = LeverInterface(env, agent)
    learner.begin(iface.context(), rng)
    prev = iface.cash(env.observe(agent))
    traj: list = []
    sig, interactions, cost_s, refused = [], 0, 0, 0
    for k in range(iface.horizon):
        u = learner.act(k)
        if u is not None:
            if budget is not None and interactions >= budget:
                refused += 1
            else:
                r = iface.apply(u)
                if r is not None:
                    if r.get("ok"):
                        interactions += 1
                        cost_s += int(r.get("cost_s") or 0)
        env.advance(iface.tick_s)
        obs = env.observe(agent)
        cash = iface.cash(obs)
        s = cash - prev
        prev = cash
        sig.append(s)
        learner.observe(k, 0.0 if blind else s)
    learner.end(learn=learn)
    return {"verified_cum": traj, "value": traj[-1] if traj else 0.0, "ticks": iface.horizon,
            "interactions": interactions, "refused_beyond_budget": refused, "action_cost_s": cost_s,
            "cpu_s": time.process_time() - c0, "wall_s": time.perf_counter() - t0,
            "observed_signal_sum": float(sum(sig)), "n_levers": len(iface.names)}


# ====================================================================== checkpoints
def _sha_file(p: str) -> str:
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def save_checkpoint(learner, directory: str) -> dict:
    """Write a checkpoint (`fresh.save_checkpoint`): arch.json (immutable config bound to the architecture code),
    params.npz (authorised parameters), memory.json and optimizer.json (non-parameter state, never loaded by
    weights-only evaluation). The host copies arch.json and params.npz out and hashes them itself."""
    from crucible.research.v5.learners import code_digest, params_hash
    os.makedirs(directory, exist_ok=True)
    arch = dict(learner.config(), code_digest=code_digest())
    ap = os.path.join(directory, "arch.json")
    with open(ap, "w") as fh:
        json.dump(arch, fh, sort_keys=True)
    params = {k: np.asarray(v, dtype=np.float64) for k, v in learner.parameters().items()}
    pp = os.path.join(directory, "params.npz")
    with open(pp, "wb") as fh:
        np.savez(fh, **params)
    with open(os.path.join(directory, "memory.json"), "w") as fh:
        json.dump(learner.memory_state(), fh)
    with open(os.path.join(directory, "optimizer.json"), "w") as fh:
        json.dump(learner.optimizer_state(), fh)
    man = {"dir": directory, "arch_sha256": _sha_file(ap), "params_hash": params_hash(params),
           "arch": arch["arch"], "n_params": int(sum(a.size for a in params.values()))}
    with open(os.path.join(directory, "manifest.json"), "w") as fh:
        json.dump(man, fh, sort_keys=True)
    return man


# ====================================================================== the hosted-learner child (research.v5.hosted)
class RelayEnv:
    """The learner's environment in a `HostedLearner` child: participant operations relayed by the harness, which
    holds the ticket and the evaluator's participant channel (`hosted._RelayEnv` before DEF-O-32)."""
    reward_mode = "observation_only"

    def __init__(self, rf, wf):
        self._rf, self._wf = rf, wf
        self.changes = 0

    def _v(self, op, *a):
        self._wf.write(json.dumps({"p": op, "a": list(a)}) + "\n")
        self._wf.flush()
        r = json.loads(self._rf.readline())
        if not r.get("ok"):
            raise EvaluatorError(r.get("error"))
        return r["value"]

    def agents(self):
        return self._v("agents")

    def observe(self, agent):
        return self._v("observe", agent)

    def tools(self, agent):
        return self._v("tools", agent)

    def execute(self, agent, action):
        return self._v("execute", agent, action)

    def advance(self, seconds):
        return self._v("advance", int(seconds))

    def observe_since(self, agent, cursor):
        return tuple(self._v("observe_since", agent, int(cursor)))

    def reward(self, agent):
        return 0.0


def hosted_child() -> None:
    """The `HostedLearner` child's main loop (inside the jail): build the learner named by the first control line,
    then serve ``episode`` / ``call`` / ``close`` commands; JSON lines on stdin/stdout only."""
    import importlib
    import sys
    rf, wf = sys.stdin, sys.stdout
    sys.stdout = sys.stderr                      # stray prints of the learner must not corrupt the control pipe

    def reply(obj):
        wf.write(json.dumps(obj, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)) + "\n")
        wf.flush()
    spec = json.loads(rf.readline())
    mod, fn = spec["entry"].split(":")
    kw = dict(spec.get("kw") or {})
    try:
        learner = getattr(importlib.import_module(mod), fn)(**kw)
    except Exception as e:  # noqa: BLE001 - reported to the harness
        reply({"ready": False, "error": f"{type(e).__name__}: {str(e)[:300]}"})
        return
    reply({"ready": True, "pid": os.getpid(), "uid": os.getuid()})
    while True:
        line = rf.readline()
        if not line:
            return
        req = json.loads(line)
        cmd = req.get("cmd")
        try:
            if cmd == "episode":
                rec = run_episode(RelayEnv(rf, wf), learner, learn=bool(req["learn"]),
                                  rng=np.random.default_rng(int(req["seed"])), budget=req.get("budget"))
                reply({"done": {k: rec[k] for k in ("ticks", "interactions", "refused_beyond_budget",
                                                    "observed_signal_sum", "n_levers")}})
            elif cmd == "call":
                m = req["method"]
                if m == "parameters_digest":
                    h = hashlib.sha256()
                    for k, v in sorted(learner.parameters().items()):
                        h.update(k.encode())
                        h.update(np.ascontiguousarray(v).tobytes())
                    out = h.hexdigest()
                elif m == "arch":
                    out = getattr(learner, "arch", None)
                else:
                    out = getattr(learner, m)()
                reply({"value": out})
            elif cmd == "close":
                reply({"closed": True})
                return
            else:
                reply({"error": f"unknown command {cmd!r}"})
        except Exception as e:  # noqa: BLE001 - the learner's failure is reported, never raised in the harness
            reply({"error": f"{type(e).__name__}: {str(e)[:300]}"})

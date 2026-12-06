"""The simulator role: one world pool, VecEnv per learner channel, C6F1 frames (ISOLATION_DESIGN.md sections 2 and 4).

Run inside the simulator jail by the launcher (`serve(ctl, l_fds, e_fd, store)`). Control requests (orchestrator,
JSON lines): ``configure`` (world config, backend ref|jax, worlds, signal mode, horizon, order, reset seed, and the
pool: training seeds, or a sealed set fetched from the evaluator), ``serve`` (start serving every L-channel),
``status``, ``audit`` (every frame header sent to learners: op, keys, array names/dtypes/shapes), ``close``.

L-channel ops (learner -> simulator): ``hello`` (protocol check; reply: the spec - observation shapes, number of
actions, worlds and agents, nothing else), ``reset`` (no seed from the learner: the configured reset key decides the
world order), ``step`` (``actions`` int32 [n_worlds, n_agents]; reply: grid, vec, reward, done, valid), ``close``.
Anything else is refused with an error frame; a frame the decoder cannot delimit (bad magic, oversized, truncated)
closes that channel. Each channel is served by its own thread with its own VecEnv over the shared pool, so a learner
that stalls mid-frame blocks only its own channel, never the control pipe or the evaluator channel.

E-channel (simulator -> evaluator): ``pool`` {set, n, cfg} -> the sealed worlds' params and initial states, with
aliases instead of seeds (the evaluator replaces the agent-order seed param; `crucible6.iso.evaluator`).
"""
from __future__ import annotations

import json
import os
import socket
import threading
import time

import numpy as np

from crucible6_client import frames
from crucible6_client.env import PROTOCOL

L_OPS = ("hello", "reset", "step", "close")
MAX_IN = 1 << 20                  # learner -> simulator frames (actions) are small
MAX_E = 256 * 2**20
SPEC_KEYS = ("obs_shapes", "n_actions", "n_worlds", "n_agents")


def wire_cast(obs: dict, reward=None, done=None, valid=None) -> dict:
    """The arrays a learner receives, as the wire carries them (also what the in-process baseline of the Track A
    equivalence demo applies to its local VecEnv, so both runs see identical values)."""
    out = {"grid": np.ascontiguousarray(np.asarray(obs["grid"], np.float32)),
           "vec": np.ascontiguousarray(np.asarray(obs["vec"], np.float32))}
    if reward is not None:
        out.update(reward=np.ascontiguousarray(np.asarray(reward, np.float32)),
                   done=np.ascontiguousarray(np.asarray(done, bool)),
                   valid=np.ascontiguousarray(np.asarray(valid, bool)))
    return out


class _World:
    """The configured experiment: config, pool and VecEnv factory."""

    def __init__(self, req: dict, e_sock):
        from crucible6.config import WorldConfig
        from crucible6.env.pool import WorldPool
        self.cfg = WorldConfig.from_json(req["cfg"])
        self.backend = str(req.get("backend", "ref"))
        self.n_worlds, self.mode = int(req["n_worlds"]), str(req.get("mode", "viability"))
        self.horizon = int(req.get("horizon") or self.cfg.horizon)
        self.order = str(req.get("order", "shuffle"))
        self.reset_seed = int(req.get("reset_seed", 0))
        pool = req["pool"]
        if pool["kind"] == "training":
            self.pool = WorldPool.build(self.cfg, [int(s) for s in pool["seeds"]], workers=1)
            self.sealed = False
        elif pool["kind"] == "sealed":
            if e_sock is None:
                raise ValueError("a sealed pool needs the evaluator channel")
            frames.send(e_sock, {"op": "pool", "set": str(pool["set"]), "n": int(pool["n"]), "cfg": req["cfg"]})
            h, a = frames.recv(e_sock, MAX_E)
            if not h.get("ok"):
                raise ValueError(f"the evaluator refused the sealed pool: {h.get('error')}")
            n = int(h["n"])
            params = [{k: a[f"p{i}/{k}"] for k in h["param_keys"]} for i in range(n)]
            states = [{k: a[f"s{i}/{k}"] for k in h["state_keys"]} for i in range(n)]
            self.pool = WorldPool(self.cfg, list(range(n)), params, states, [{"alias": x} for x in h["aliases"]])
            self.sealed = True
        else:
            raise ValueError(f"unknown pool kind {pool['kind']!r}")

    def make_env(self):
        from crucible6.env.vecenv import VecEnv
        return VecEnv(self.cfg, backend=self.backend, n_worlds=self.n_worlds, mode=self.mode, horizon=self.horizon,
                      pool=self.pool, order=self.order)

    def reset_key(self):
        if self.order != "shuffle":
            return None
        import jax
        return jax.random.PRNGKey(self.reset_seed)

    def spec(self) -> dict:
        from crucible6 import schema
        return {"obs_shapes": {k: list(v) for k, v in schema.obs_shapes(self.cfg).items()},
                "n_actions": int(schema.n_actions(self.cfg)), "n_worlds": self.n_worlds,
                "n_agents": int(self.cfg.n_agents)}


class _Channel(threading.Thread):
    def __init__(self, server, fd: int, idx: int):
        super().__init__(daemon=True, name=f"l-channel-{idx}")
        self.server, self.idx = server, idx
        self.sock = socket.socket(fileno=fd)
        self.env = None
        self.reset_done = False

    def _send(self, header: dict, arrays: dict | None = None) -> None:
        self.server.record(header, arrays)
        frames.send(self.sock, header, arrays)

    def _refuse(self, seq, why: str) -> None:
        self.server.refused.append({"channel": self.idx, "why": why[:200]})
        try:
            self._send({"op": "error", "ok": False, "seq": seq, "error": why[:200]})
        except OSError:
            pass

    def run(self) -> None:
        try:
            self._serve()
        finally:
            try:
                self.sock.close()
            except OSError:
                pass

    def _serve(self) -> None:
        w = self.server.world
        while True:
            try:
                h, a = frames.recv(self.sock, MAX_IN)
            except frames.FrameError as e:
                if str(e) == "the channel closed":
                    return
                self._refuse(None, f"refused frame: {e}")
                if e.fatal:
                    return
                continue
            except OSError:
                return
            op, seq = h["op"], h.get("seq")
            seq = seq if isinstance(seq, int) and not isinstance(seq, bool) else None
            if op not in L_OPS:
                self._refuse(seq, f"{op[:40]!r} is not a learner operation")
                continue
            try:
                if op == "hello":
                    if h.get("protocol") != PROTOCOL:
                        self._refuse(seq, "unknown protocol")
                        continue
                    if w is None:
                        self._refuse(seq, "no world is configured")
                        continue
                    if self.env is None:
                        self.env = w.make_env()
                    self._send({"op": "hello", "ok": True, "seq": seq, "spec": w.spec()})
                elif op == "close":
                    self._send({"op": "close", "ok": True, "seq": seq})
                    return
                elif self.env is None:
                    self._refuse(seq, "hello first")
                elif op == "reset":
                    obs = self.env.reset(w.reset_key())
                    self.reset_done = True
                    self._send({"op": "reset", "ok": True, "seq": seq}, wire_cast(obs))
                elif op == "step":
                    act = a.get("actions")
                    want = (w.n_worlds, int(w.cfg.n_agents))
                    if not self.reset_done:
                        self._refuse(seq, "reset first")
                    elif set(a) != {"actions"} or act is None or act.dtype.str != "<i4" or tuple(act.shape) != want:
                        self._refuse(seq, f"step takes one int32 array 'actions' of shape {list(want)}")
                    else:
                        obs, r, done, info = self.env.step(act)
                        self._send({"op": "step", "ok": True, "seq": seq}, wire_cast(obs, r, done, info["valid"]))
                        self.server.steps += 1
            except Exception as e:  # noqa: BLE001 - a world error goes back as an error frame, the server keeps going
                self._refuse(seq, f"{type(e).__name__}: {str(e)[:150]}")


class _Server:
    def __init__(self, l_fds, e_fd: int, store: str):
        self.l_fds, self.store = list(l_fds), store
        self.e_sock = socket.socket(fileno=e_fd) if e_fd is not None and e_fd >= 0 else None
        self.world = None
        self.channels: list = []
        self.refused: list = []
        self.audit: list = []
        self.steps = 0
        self.lock = threading.Lock()

    def record(self, header: dict, arrays: dict | None) -> None:
        with self.lock:
            if len(self.audit) < 200_000:
                self.audit.append({"op": header.get("op"), "keys": sorted(header),
                                   "spec_keys": sorted(header["spec"]) if "spec" in header else None,
                                   "header": json.dumps(header, sort_keys=True, default=str)[:2000],
                                   "arrays": {k: [np.asarray(v).dtype.str, list(np.shape(v))]
                                              for k, v in (arrays or {}).items()}})

    def handle(self, req: dict) -> dict:
        op = req.get("op")
        if op == "configure":
            self.world = _World(req, self.e_sock)
            snap = os.path.join(self.store, "world_snapshot.npz")      # the simulator's own store (E11.C1 target)
            p0 = self.world.pool.params[0]
            np.savez(snap, **{k: np.asarray(v) for k, v in p0.items()})
            return {"ok": True, "spec": self.world.spec(), "sealed": self.world.sealed, "snapshot": snap,
                    "pid": os.getpid()}
        if op == "serve":
            for i, fd in enumerate(self.l_fds):
                ch = _Channel(self, fd, i)
                ch.start()
                self.channels.append(ch)
            return {"ok": True, "channels": len(self.channels)}
        if op == "status":
            return {"ok": True, "steps": self.steps, "refused": list(self.refused),
                    "channels_alive": sum(c.is_alive() for c in self.channels), "t": time.time()}
        if op == "audit":
            with self.lock:
                return {"ok": True, "audit": list(self.audit)}
        if op == "hidden_params":       # leak audit (E11/v5 C18): the scan patterns' source, for the orchestrator only
            from crucible6 import schema
            if self.world is None:
                return {"ok": False, "error": "not configured"}
            worlds = [{k: {"dtype": np.asarray(v).dtype.str, "shape": list(np.shape(v)),
                           "hex": np.ascontiguousarray(np.asarray(v)).tobytes().hex()}
                       for k, v in p.items() if k in schema.HIDDEN_PARAMS} for p in self.world.pool.params]
            return {"ok": True, "cfg": self.world.cfg.to_json(), "worlds": worlds}
        if op == "probe_paths":         # audit (E11.C5): what this role itself reaches of named paths
            out = {}
            for p in req.get("paths", []):
                try:
                    out[p] = ["ok", len(os.listdir(p)) if os.path.isdir(p) else len(open(p, "rb").read(64))]
                except OSError as e:
                    out[p] = ["err", type(e).__name__]
            return {"ok": True, "reach": out}
        return {"ok": False, "error": f"unknown simulator request {op!r}"}


def serve(ctl, l_fds=(), e_fd: int = -1, store: str = ".") -> None:
    srv = _Server(l_fds, e_fd, store)
    ctl.send({"ok": True, "serving": "simulator", "pid": os.getpid(), "uid": os.getuid()})
    while True:
        req = ctl.recv()
        if req is None:
            return
        if req.get("op") == "close":
            ctl.send({"ok": True})
            return
        try:
            out = srv.handle(req)
        except Exception as e:  # noqa: BLE001
            out = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:500]}"}
        ctl.send(out)

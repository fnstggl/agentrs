"""The learner's handle on a hosted world: `RemoteVecEnv`, the VecEnv episode API (INTERFACE_CONTRACTS 5) over the
L-channel of the simulator process (C6F1 frames; crucible6_client.frames).

    env = connect()                      # the inherited L-channel (fd from C6_L_FD)
    spec = env.spec                      # Spec(obs_shapes, n_actions, n_worlds, n_agents)
    obs = env.reset()                    # the simulator chooses the worlds and their order (never the learner)
    obs, reward, done, info = env.step(actions)     # actions int32 [n_worlds, n_agents]; info = {"valid": ...}

`Spec` carries what a Track A learner may know of the interface: observation shapes and the number of actions (the
learners of crucible6.learn accept any object with `obs_shapes` and `n_actions`). Nothing else crosses the channel:
no world parameters, seeds, ids, horizon or statistics.
"""
from __future__ import annotations

import os
import socket

import numpy as np

from . import frames

PROTOCOL = "c6-learner/1"
MAX_REPLY = 256 * 2**20          # a reply frame larger than this is a protocol violation


class RemoteError(RuntimeError):
    pass


class Spec:
    def __init__(self, obs_shapes: dict, n_actions: int, n_worlds: int, n_agents: int):
        self.obs_shapes = {k: tuple(int(n) for n in v) for k, v in obs_shapes.items()}
        self.n_actions, self.n_worlds, self.n_agents = int(n_actions), int(n_worlds), int(n_agents)

    def to_dict(self) -> dict:
        return {"obs_shapes": {k: list(v) for k, v in self.obs_shapes.items()}, "n_actions": self.n_actions,
                "n_worlds": self.n_worlds, "n_agents": self.n_agents}


class RemoteVecEnv:
    def __init__(self, sock):
        self.sock = sock
        self.seq = 0
        h, _ = self._call("hello", {"protocol": PROTOCOL})
        s = h["spec"]
        self.spec = Spec(s["obs_shapes"], s["n_actions"], s["n_worlds"], s["n_agents"])
        self.n_worlds, self.n_agents = self.spec.n_worlds, self.spec.n_agents
        self.n_actions, self.obs_shapes = self.spec.n_actions, self.spec.obs_shapes

    def _call(self, op: str, fields: dict | None = None, arrays: dict | None = None):
        self.seq += 1
        frames.send(self.sock, dict(fields or {}, op=op, seq=self.seq), arrays)
        h, a = frames.recv(self.sock, MAX_REPLY)
        if not h.get("ok"):
            raise RemoteError(str(h.get("error")))
        return h, a

    def reset(self, key=None) -> dict:
        """The first observation of every world slot (`key` is ignored: worlds are the simulator's choice)."""
        _, a = self._call("reset")
        return {"grid": a["grid"], "vec": a["vec"]}

    def step(self, actions):
        acts = np.ascontiguousarray(np.asarray(actions, dtype=np.int32).reshape(self.n_worlds, self.n_agents))
        _, a = self._call("step", arrays={"actions": acts})
        return {"grid": a["grid"], "vec": a["vec"]}, a["reward"], a["done"], {"valid": a["valid"]}

    def close(self) -> None:
        try:
            self._call("close")
        except (RemoteError, frames.FrameError, OSError):
            pass
        self.sock.close()


def connect(fd: int | None = None) -> RemoteVecEnv:
    """The RemoteVecEnv over the inherited L-channel descriptor (`fd`, default the C6_L_FD environment variable)."""
    fd = int(os.environ["C6_L_FD"]) if fd is None else int(fd)
    return RemoteVecEnv(socket.socket(fileno=fd))

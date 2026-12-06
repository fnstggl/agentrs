"""The learner side of the formal submission channel (E11/v5 C16; contract v4 5.6 T8, 5.7).

The kernel, its registry, the foundation and the sealed targets live in the verifier role, an evaluator-side process
with its own uid (`crucible6.iso.verifier`). A learner reaches them only through this channel:

    f = connect_formal(fd)                       # the inherited submission-channel descriptor
    f.spec                                       # FormalEnv observation shapes and action count (no names)
    obs = f.reset(); obs, signal, done = f.step(a)   # FormalEnv hosted by the verifier
    f.submit("c6thm/1 ...")                      # canonical text only: sent as ASCII bytes, never as an object

Nothing but C6F1 frames (JSON header + raw integer arrays) crosses the channel: no pickle, no Python object, so code in
the learner process cannot reach into the kernel's objects (review M4_FORMAL_REVIEW R2-F1: in-process code could).
"""
from __future__ import annotations

import socket

import numpy as np

from . import frames

PROTOCOL = "c6formal/1"
MAX_REPLY = 64 * 2 ** 20


class FormalRemoteError(RuntimeError):
    pass


class RemoteFormal:
    def __init__(self, sock):
        self.sock, self.seq = sock, 0
        h, _ = self._call("hello", {"protocol": PROTOCOL})
        self.spec = h["spec"]
        self.n_actions = int(self.spec["n_actions"])

    def _call(self, op: str, fields: dict | None = None, arrays: dict | None = None):
        self.seq += 1
        frames.send(self.sock, dict(fields or {}, op=op, seq=self.seq), arrays)
        h, a = frames.recv(self.sock, MAX_REPLY)
        if not h.get("ok"):
            raise FormalRemoteError(str(h.get("error")))
        return h, a

    def submit(self, text: str) -> dict:
        """Submit canonical c6thm/1 text; the verifier's answer (status, registry index; reasons only if declared)."""
        raw = np.frombuffer(str(text).encode("ascii"), dtype=np.uint8)
        h, _ = self._call("submit", arrays={"text": raw})
        return {k: v for k, v in h.items() if k not in ("op", "ok", "seq", "arrays")}

    def reset(self) -> dict:
        _, a = self._call("reset")
        return a

    def step(self, action: int):
        h, a = self._call("step", {"action": int(action)})
        return a, int(h["signal"]), bool(h["done"])

    def close(self) -> None:
        self.sock.close()


def connect_formal(fd: int) -> RemoteFormal:
    return RemoteFormal(socket.socket(fileno=int(fd)))

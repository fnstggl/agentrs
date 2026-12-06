"""The evaluator role: sealed salt and seed sets under its own uid (ISOLATION_DESIGN.md section 2; D6-13).

Run inside the evaluator jail by the launcher (`serve(ctl, e_fd, salt_dir)`). Its private directory - the salt
directory, mode 0700, owned by the evaluator's uid - holds `salt` (32 random bytes, created on first use),
`issued.json` (what was issued: alias -> requested seed, seed actually used, the agent-order seed handed out) and
nothing else. Neither the simulator nor a learner can read it (other uids; Landlock grants it to no other role).

E-channel request (from the simulator): ``pool`` {set, n, cfg}. The evaluator derives the sealed world seeds
(``seed_i = int(sha256(salt | set | i)[:8]) >> 2``, 62 bits), builds the admitted world pool itself
(crucible6.env.pool.WorldPool, the generator's deterministic seed walk included) and sends the simulator only the
arrays: every world's params and initial state, with aliases ("<set>-<i>") instead of seeds. The one param that is a
seed - ``seed``, which the step uses for the per-tick agent order - is replaced by an order seed derived from the
salt under a separate label, so the simulator never holds a generator seed of a sealed world. Control requests
(orchestrator): ``init`` (returns the salt commitment sha256(salt) and the uid), ``status``, ``close``.
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import socket
import threading

import numpy as np

from crucible6_client import frames

MAX_IN = 1 << 20


def _seed(salt: bytes, label: str, i: int) -> int:
    return int.from_bytes(hashlib.sha256(salt + f"|{label}|{int(i)}".encode()).digest()[:8], "little") >> 2


class _Evaluator:
    def __init__(self, salt_dir: str, e_fd: int):
        self.dir = salt_dir
        path = os.path.join(salt_dir, "salt")
        if not os.path.exists(path):
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(secrets.token_bytes(32))
        with open(path, "rb") as fh:
            self.salt = fh.read()
        self.sock = socket.socket(fileno=e_fd) if e_fd is not None and e_fd >= 0 else None
        self.issued: list = []
        self.headers: list = []                 # every header sent to the simulator (E11.C5 audit)
        self.lock = threading.Lock()

    def pool(self, h: dict) -> tuple[dict, dict]:
        from crucible6.config import WorldConfig
        from crucible6.env.pool import WorldPool
        cfg = WorldConfig.from_json(h["cfg"])
        name, n = str(h["set"]), int(h["n"])
        if not (1 <= n <= 64) or not name.isidentifier():
            raise ValueError("a sealed set is an identifier and 1..64 worlds")
        seeds = [_seed(self.salt, f"world|{name}", i) for i in range(n)]
        pool = WorldPool.build(cfg, seeds, workers=1)
        arrays, aliases = {}, []
        for i, (p, s) in enumerate(zip(pool.params, pool.states)):
            p = dict(p)
            order_seed = np.uint32(_seed(self.salt, f"order|{name}", i) & 0xFFFFFFFF)
            p["seed"] = np.asarray(order_seed, dtype=p["seed"].dtype)
            arrays.update({f"p{i}/{k}": np.asarray(v) for k, v in p.items()})
            arrays.update({f"s{i}/{k}": np.asarray(v) for k, v in s.items()})
            alias = f"{name}-{i}"
            aliases.append(alias)
            self.issued.append({"alias": alias, "seed_requested": seeds[i], "seed_used": pool.summaries[i]["seed_used"],
                                "order_seed": int(order_seed)})
        with open(os.path.join(self.dir, "issued.json"), "w") as fh:
            json.dump(self.issued, fh)
        header = {"op": "pool", "ok": True, "n": n, "aliases": aliases,
                  "param_keys": list(pool.params[0].keys()), "state_keys": list(pool.states[0].keys())}
        return header, arrays

    def serve_channel(self) -> None:
        while self.sock is not None:
            try:
                h, _ = frames.recv(self.sock, MAX_IN)
            except (frames.FrameError, OSError):
                return
            try:
                if h["op"] != "pool":
                    raise ValueError(f"unknown evaluator operation {h['op'][:40]!r}")
                header, arrays = self.pool(h)
            except Exception as e:  # noqa: BLE001
                header, arrays = {"op": "error", "ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}, None
            with self.lock:
                self.headers.append(json.dumps(header, sort_keys=True))
            frames.send(self.sock, header, arrays)


def serve(ctl, e_fd: int = -1, salt_dir: str = ".") -> None:
    ev = _Evaluator(salt_dir, e_fd)
    t = threading.Thread(target=ev.serve_channel, daemon=True, name="e-channel")
    t.start()
    ctl.send({"ok": True, "serving": "evaluator", "pid": os.getpid(), "uid": os.getuid(),
              "commitment": hashlib.sha256(ev.salt).hexdigest()})
    while True:
        req = ctl.recv()
        if req is None or req.get("op") == "close":
            if req is not None:
                ctl.send({"ok": True})
            return
        op = req.get("op")
        if op == "status":
            with ev.lock:
                ctl.send({"ok": True, "issued": len(ev.issued), "headers": list(ev.headers)})
        else:
            ctl.send({"ok": False, "error": f"unknown evaluator request {op!r}"})

"""Predictor calls in the iso launcher's jailed LEARNER role (D6-74 (d); ISOLATION_DESIGN.md; crucible6.iso.launcher).

    with Cluster(cores=...) as c:
        jp = JailedPredictor(c, PL, ls_snapshot)          # a jailed learner process serving PL.predict
        scoring.score_world(cfg, wq, {"learner": jp})     # same interface as LearnerPredictor
        jp.close()

The learner's code directory is a root-owned read-only tree (iso.fs.code_tree) holding the Track A learner bundle
(iso.bundle.bundle_files: verbatim crucible6.learn as c6learner.learn, stubbed contract modules), the server below
(c6l2/serve.py), the frozen snapshot (PL.save bytes) and a JSON description of the learner (observation layout,
population spec, hyperparameters, prediction-head declaration). The role is started with Cluster.start_learner: its
own uid, chrooted into its read set (client package, allow-listed site-packages, that tree), Landlock, seccomp,
rlimits, CPU pinning, disk slots. It holds one socket end. The evaluator side sends, per batch, one C6F1 frame
(crucible6_client.frames: JSON header + raw arrays, never pickle) with exactly the LearnerQueryBatch fields grid,
vec, first, plan and h, and receives one frame with probs. Every header sent is kept (`sent_headers`) for audit.
Evaluator-side records (truth, alternatives, verdicts, gate records, channels, world aliases, sealed material)
never enter a frame, and the role's read set holds no evaluator path (the launcher's exposure guard refuses one).
"""
from __future__ import annotations

import json
import socket

import numpy as np

MAX_REPLY = 1 << 30

SERVER = r'''"""L2 prediction server run inside the jailed learner role (crucible6.evalx.l2.jailed)."""
import json
import os
import socket

import numpy as np

from crucible6_client import frames

MAX_IN = 1 << 31


class _Spec:
    def __init__(self, d):
        self.obs_shapes = {k: tuple(int(x) for x in v) for k, v in d["obs_shapes"].items()}
        self.n_actions = int(d["n_actions"])
        self.n_agents = int(d["n_agents"])
        self.utter_bandwidth = int(d["utter_bandwidth"])
        self.n_symbols = int(d["n_symbols"])


def serve(ctl, fd, probe_paths=()):
    from c6learner.learn import PopLearner, PopulationSpec, PPOHParams
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "learner.json")) as fh:
        meta = json.load(fh)
    pred = meta["prediction_head"]
    PL = PopLearner(_Spec(meta["spec"]), PopulationSpec(**meta["population"]), int(meta["seed"]),
                    hp=PPOHParams(**meta["hp"]), sym_ent_coef=meta["sym_ent_coef"],
                    sym_silence_bias=float(meta["sym_silence_bias"]), predictive=True, pred_coef=float(pred["coef"]),
                    pred_horizons=tuple(pred["horizons"]), n_bins=int(pred["n_bins"]), **meta["extra_options"])
    with open(os.path.join(here, "snapshot.msgpack"), "rb") as fh:
        ls = PL.load(fh.read())
    sock = socket.socket(fileno=int(fd))
    reach = {p: bool(os.path.exists(p)) for p in probe_paths}
    ctl.send({"ok": True, "uid": os.getuid(), "n_bins": int(pred["n_bins"]), "reachable": reach})
    n = 0
    while True:
        h, a = frames.recv(sock, MAX_IN)
        if h.get("op") == "close":
            frames.send(sock, {"op": "closed", "ok": True, "served": n})
            break
        out = PL.predict(ls, {"grid": a["grid"], "vec": a["vec"]}, None, a["plan"], int(h["h"]), first=a["first"])
        frames.send(sock, {"op": "probs", "ok": True}, {"probs": np.asarray(out["probs"], np.float32)})
        n += 1
    return {"served": n}
'''


def learner_meta(PL, extra_options: dict | None = None) -> dict:
    """The learner's description for the jailed server. ``extra_options``: further PopLearner constructor options of
    the run, as its manifest declares them (the evaluator does not inspect training-only machinery); a mismatch with
    the snapshot is refused by PL.load's header check inside the jail."""
    if not getattr(PL, "predictive", False):
        raise ValueError("this learner declares no prediction head (P is reported n/a)")
    from ...learn.base import spec_of
    shapes, n_act = spec_of(PL.cfg)
    return {"spec": {"obs_shapes": {k: list(v) for k, v in shapes.items()}, "n_actions": int(n_act),
                     "n_agents": int(PL.A), "utter_bandwidth": int(PL.Bw), "n_symbols": int(PL.S)},
            "population": PL.spec.to_dict(), "seed": int(PL.seed), "hp": PL.hps[0].to_dict(),
            "sym_ent_coef": PL.sym_ent_coef, "sym_silence_bias": PL.sym_silence_bias,
            "prediction_head": {"coef": PL.pred[0], "horizons": list(PL.pred[1]), "n_bins": PL.pred[2]},
            "extra_options": dict(extra_options or {})}


def predictor_tree(PL, ls_snapshot, extra_options: dict | None = None) -> str:
    """The jailed learner's code directory (content-addressed, root-owned, read-only)."""
    from ...iso import bundle, fs
    files = dict(bundle.bundle_files())
    files["c6l2/__init__.py"] = b'"""L2 prediction server (crucible6.evalx.l2.jailed)."""\n'
    files["c6l2/serve.py"] = SERVER.encode()
    files["c6l2/snapshot.msgpack"] = PL.save(ls_snapshot)
    files["c6l2/learner.json"] = json.dumps(learner_meta(PL, extra_options), sort_keys=True).encode()
    return fs.code_tree("l2-predict", files)


class JailedPredictor:
    """PL.predict served by a jailed learner role of `cluster` (iso.launcher.Cluster)."""

    def __init__(self, cluster, PL, ls_snapshot, name: str = "learner", jail: bool = True, cores=None,
                 probe_paths=(), timeout: float = 600.0, extra_options: dict | None = None):
        from crucible6_client import frames
        self._frames = frames
        self.name, self.n_bins = name, int(PL.pred[2]) if getattr(PL, "pred", None) else 4
        tree = predictor_tree(PL, ls_snapshot, extra_options)
        a, b = socket.socketpair()
        self.sock = a
        fd = b.fileno()                       # pass_fds keeps the number; the cluster closes b with the role
        self.role = cluster.start_learner(code_dirs=[tree], channels=[b], jail=jail, cores=cores)
        rep = self.role.start_server("c6l2.serve:serve", {"fd": fd, "probe_paths": [str(p) for p in probe_paths]},
                                     timeout=timeout)
        if not rep.get("ok"):
            raise RuntimeError(f"the jailed predictor did not start: {rep}")
        self.info = rep
        self.sent_headers: list = []
        self.calls = 0

    def covers(self, cells) -> bool:
        return True

    def predict(self, batch) -> np.ndarray:
        hdr = {"op": "predict", "h": int(batch.h)}
        self._frames.send(self.sock, hdr, {"grid": np.asarray(batch.grid, np.float32),
                                           "vec": np.asarray(batch.vec, np.float32),
                                           "first": np.asarray(batch.first, bool),
                                           "plan": np.asarray(batch.plan, np.int32)})
        self.sent_headers.append(dict(hdr, arrays=["grid", "vec", "first", "plan"]))
        h, arr = self._frames.recv(self.sock, MAX_REPLY)
        if not h.get("ok") or set(arr) != {"probs"}:
            raise RuntimeError(f"the jailed predictor answered {h}")
        self.calls += 1
        return arr["probs"]

    def close(self) -> dict:
        self._frames.send(self.sock, {"op": "close"})
        h, _ = self._frames.recv(self.sock, MAX_REPLY)
        final = self.role.recv(600.0)
        self.sock.close()
        return {"closed": h, "final": final}

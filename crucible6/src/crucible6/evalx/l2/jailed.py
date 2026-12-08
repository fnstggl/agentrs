"""Predictor calls in the iso launcher's jailed LEARNER role (D6-74 (d); ISOLATION_DESIGN.md; crucible6.iso.launcher).

    with Cluster(cores=...) as c:
        jp = JailedPredictor(c, cfg, snapshot_bytes, manifest)   # a jailed learner process serving PL.predict
        scoring.score_world(cfg, wq, {"learner": jp})           # same interface as LearnerPredictor
        jp.close()

The learner is rebuilt from its SNAPSHOT HEADER (PopLearner.save: population spec, hyperparameters, the prediction
head's declaration with its action_blind / window_stride options, entropy and silence options) and its run MANIFEST
(the seed; the manifest's learner_header and prediction record must agree with the snapshot's header), never from
options typed by hand (D6-79 ruling 3). A header that declares anything else is refused. `in_process_learner` is the
same rebuild in this process (the non-jailed comparison).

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
    import c6learner.schema as _stub
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "learner.json")) as fh:
        meta = json.load(fh)
    if not hasattr(_stub, "A_WAIT"):          # the bundle's schema stub lacks the public WAIT id (action-blind head)
        _stub.A_WAIT = int(meta["wait_action"])
    PL = PopLearner(_Spec(meta["spec"]), PopulationSpec(**meta["population"]), int(meta["seed"]),
                    hp=PPOHParams(**meta["hp"]), **meta["options"])
    with open(os.path.join(here, "snapshot.msgpack"), "rb") as fh:
        ls = PL.load(fh.read())
    sock = socket.socket(fileno=int(fd))
    reach = {p: bool(os.path.exists(p)) for p in probe_paths}
    ctl.send({"ok": True, "uid": os.getuid(), "n_bins": int(PL.pred[2]), "reachable": reach,
              "header": PL.header()})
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


HEADER_KEYS = frozenset({"learner", "version", "spec", "obs_shapes", "n_actions", "Bw", "S", "hparams",
                         "sym_ent_coef", "sym_silence_bias", "prediction_head"})
HEAD_KEYS = frozenset({"coef", "horizons", "n_bins", "action_blind", "window_stride"})


def snapshot_header(snapshot: bytes) -> dict:
    from flax import serialization
    return json.loads(serialization.msgpack_restore(snapshot)["header"])


def learner_meta(cfg, snapshot: bytes, manifest: dict | None = None) -> dict:
    """The jailed server's description of the learner, DERIVED from the snapshot's header (and the run manifest):
    observation layout and action count (checked against cfg), population spec, hyperparameters and every declared
    constructor option. Refuses a header without a prediction head, with keys outside HEADER_KEYS / HEAD_KEYS, a layout
    that is not cfg's, or a manifest that disagrees with it."""
    from ... import schema
    h = snapshot_header(snapshot)
    if h.get("learner") != "pop_ppo_rnn":
        raise ValueError(f"not a population learner snapshot: {h.get('learner')!r}")
    extra = sorted(set(h) - HEADER_KEYS)
    if extra:
        raise ValueError(f"the snapshot header declares options the evaluator does not rebuild: {extra}")
    head = h.get("prediction_head")
    if not head:
        raise ValueError("this learner declares no prediction head (P is reported n/a, contract v4 7.2)")
    if set(head) - HEAD_KEYS:
        raise ValueError(f"unknown prediction-head options {sorted(set(head) - HEAD_KEYS)}")
    shapes = {k: [int(x) for x in v] for k, v in schema.obs_shapes(cfg).items()}
    if {k: [int(x) for x in v] for k, v in h["obs_shapes"].items()} != shapes or int(h["n_actions"]) != \
            int(schema.n_actions(cfg)):
        raise ValueError("the snapshot's observation layout or action count is not this configuration's")
    options = {"predictive": True, "pred_coef": float(head["coef"]),
               "pred_horizons": [int(x) for x in head["horizons"]],
               "n_bins": int(head["n_bins"]), "action_blind": bool(head.get("action_blind", False)),
               "pred_stride": int(head.get("window_stride", 1))}
    if "sym_ent_coef" in h:
        options["sym_ent_coef"] = float(h["sym_ent_coef"])
    if "sym_silence_bias" in h:
        options["sym_silence_bias"] = float(h["sym_silence_bias"])
    seed = 0
    if manifest is not None:
        if "learner_header" in manifest and json.loads(json.dumps(manifest["learner_header"], sort_keys=True)) != \
                json.loads(json.dumps(h, sort_keys=True)):
            raise ValueError("the run manifest's learner_header differs from the snapshot's header")
        pr = manifest.get("prediction")
        if pr is not None and (bool(pr.get("action_blind", False)) != options["action_blind"]
                               or int(pr.get("window_stride", 1)) != options["pred_stride"]):
            raise ValueError("the run manifest's prediction record differs from the snapshot's header")
        seed = int(manifest.get("seed", 0))
    return {"spec": {"obs_shapes": shapes, "n_actions": int(h["n_actions"]), "n_agents": int(cfg.n_agents),
                     "utter_bandwidth": int(h["Bw"]), "n_symbols": int(h["S"])}, "wait_action": int(schema.A_WAIT),
            "population": h["spec"], "seed": seed, "hp": h["hparams"][0], "options": options}


def in_process_learner(cfg, snapshot: bytes, manifest: dict | None = None):
    """(PL, ls): the same rebuild in this process, for the non-jailed comparison."""
    from ...learn import PopLearner, PopulationSpec, PPOHParams
    m = learner_meta(cfg, snapshot, manifest)
    PL = PopLearner(cfg, PopulationSpec(**m["population"]), m["seed"], hp=PPOHParams(**m["hp"]), **m["options"])
    return PL, PL.load(snapshot)


def predictor_tree(cfg, snapshot: bytes, manifest: dict | None = None) -> str:
    """The jailed learner's code directory (content-addressed, root-owned, read-only)."""
    from ...iso import bundle, fs
    files = dict(bundle.bundle_files())
    files["c6l2/__init__.py"] = b'"""L2 prediction server (crucible6.evalx.l2.jailed)."""\n'
    files["c6l2/serve.py"] = SERVER.encode()
    files["c6l2/snapshot.msgpack"] = bytes(snapshot)
    files["c6l2/learner.json"] = json.dumps(learner_meta(cfg, snapshot, manifest), sort_keys=True).encode()
    return fs.code_tree("l2-predict", files)


class JailedPredictor:
    """PL.predict of a snapshot served by a jailed learner role of `cluster` (iso.launcher.Cluster); the learner is
    rebuilt from the snapshot's header and the run manifest (`learner_meta`)."""

    def __init__(self, cluster, cfg, snapshot: bytes, manifest: dict | None = None, name: str = "learner",
                 jail: bool = True, cores=None, probe_paths=(), timeout: float = 600.0):
        from crucible6_client import frames
        self._frames = frames
        self.name = name
        self.meta = learner_meta(cfg, snapshot, manifest)
        self.n_bins = int(self.meta["options"]["n_bins"])
        tree = predictor_tree(cfg, snapshot, manifest)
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

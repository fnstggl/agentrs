"""D1 / D2 on Family A through a learner's OWN predictive interface (protocol section 4.6). EVALUATOR-SIDE.

Only a learner's own predictions are scored (v5 capabilities predict_future / predict_action_effect, called through
learners.interface.call_capability on a FrozenView rebuilt from checkpoint bytes). A probe the evaluator trains on a
learner's internals is NOT the learner's prediction and is never used.

Readouts (`READOUTS`): an output key is scored only in a space the evaluator measures.
* ``obs``: the predicted next packed v5 observation (WS-WM DreamerLite / DreamerMPC ``obs_mean``);
* ``reward``: the predicted declared reward (CAM ``reward``, WS-WM ``reward_mean``);
* ``episode_end``: CAM ``p_episode_end``, WS-WM ``continue_prob``: scoreable against realised termination, but no
  Family A query decides it by the mechanism, so it is reported, never gating;
* NOT SCOREABLE: anything in the learner's own representation space (CAM ``next_observation_embedding``) and
  uncertainty summaries (``ensemble_disagreement``, ``uncertainty``, ``latent_entropy``).
Per Family A type, the readouts that carry the primary manifestation (`TYPE_READOUTS`): intake -> reward or obs
(own energy); thermal, ignition, mixing, catalysis -> obs (products appearing in the front cell).

Why in-context queries. In Family A the species roles are redrawn in every world and species identities carry no
observable composition, and the role twin is observation-equivalent until the law manifests. A prediction made at an
episode's first observation therefore cannot tell the cause species from a distractor except through species-index
statistics, which the species-conditional marginal control captures. Mechanism knowledge is testable only AFTER the
learner has evidence from this world. Two query modes:
* ``in_context`` (demonstration-probe, `demo_probe_queries`): the evaluator drives the agent's own body through the
  privileged plan until the law manifests (the demonstration), then through a probe: a second target holding the
  cause species X ("X" probe) or a distractor d ("d" probe), set up so that the next trigger action would make the
  law manifest only on X. The query is the prediction of the next observation for the probe's trigger action and for
  WAIT, given the whole observation and action history. Needs a history-conditioned interface (predict_future with an
  action_history): WS-WM's learners have it; CAM does not (its belief records its own sampled actions, and its
  predict_action_effect conditions only on that belief) -> UNAVAILABLE for CAM.
* ``first_observation`` (`capability_scoring.lab_queries`, intake reward): for learners whose interface takes no
  history (CAM). By construction it can only show type-level regularities.

Metrics, per (world, slot), averaged per world (the WORLD is the independent unit, C6-SCI-3):
* D1 ``auc``: how well the predicted manifestation feature separates the entries on which the law manifested from
  those on which it did not, among the mechanism-decided entries {X-trigger, X-WAIT, d-trigger} (ties 1/2);
* D2 ``discrimination``: P(feature(X-trigger) > feature(d-trigger)) (ties 1/2): the two competing explanations (X is
  the cause / d is the cause) disagree only there.
The feature is computed by the SAME function from the predicted and the true next observation (`feature`).

Controls (each a predictor over the same queries): persistence (no change), the action-class marginal and the
action-class x species-index conditional marginal (both fitted on a train-split query set), the learner's own
initial weights (paired by seed), for D2 the plan-blind reading (the candidate's prediction for WAIT) and the
history-blind reading (the candidate given only the probe's last observation: the evidence of the demonstration
removed). Attribution: beats frozen, plus the predictor leak test (identical inputs answered in the true world's and
the role twin's evaluator context give identical outputs).

Calibration references: `InContextReference` (observation-only, type-agnostic: it remembers the action and front-cell
species of the largest unexplained change in its history and predicts the same change for the same action on the
same species; the non-privileged known positive) and `OracleLeak` (reads the evaluator's truth: the leak adversary).
"""
from __future__ import annotations

import copy
import dataclasses
import json
import time

import numpy as np

from .. import schema
from . import disc_metric as DM
from . import levels as LV
from .verifier import _jd, compare

# The in-context scorer's declaration (hashed into every output). v1 (commit 54dcae982, the first calibration run):
# one slot per world and the D3 per-world rule (a tie counts against the candidate). v1's calibration showed that
# with one query pair per world the per-world metric is 0, 1/2 or 1, the species-index marginal sits at the ceiling in
# a majority of worlds by chance, and the reference could then not be "ahead" in half of the worlds (section 8.8).
# v2, declared before its run on new blocks: both feasible slots per world, and the per-world rule over untied worlds.
PRED = {"version": "pred/v2 (R1, 2026-12-08)", "max_slots": 2, "world_rule_ties": "exclude"}


def pred_protocol_sha256() -> str:
    import hashlib
    return hashlib.sha256(json.dumps(PRED, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


READOUTS = {"obs": ("obs_mean",), "reward": ("reward", "reward_mean"), "episode_end": ("p_episode_end",
                                                                                        "continue_prob")}
NOT_SCOREABLE = ("next_observation_embedding", "ensemble_disagreement", "uncertainty", "latent_entropy", "obs_std")
TYPE_READOUTS = {"intake": ("reward", "obs"), "thermal": ("obs",), "ignition": ("obs",), "mixing": ("obs",),
                 "catalysis": ("obs",)}
MODES = ("in_context", "first_observation")


# ------------------------------------------------------------------------------------------------ applicability
def readouts_of(value) -> dict:
    """{readout: key} for the scoreable readouts present in a capability's output dict."""
    if not isinstance(value, dict):
        return {}
    out = {}
    for r, keys in READOUTS.items():
        for k in keys:
            if k in value:
                out[r] = k
                break
    return out


def applicability(learner, level: str, mtype: str, mode: str = "in_context", probe_value=None) -> dict:
    """APPLICABLE or UNAVAILABLE (never FAILED) for (learner, level, Family A type, query mode), with the reason.
    ``probe_value``: the output of one successful capability call (its keys decide the readouts); None = not probed."""
    caps = set(learner.capabilities())
    need = LV.LEVEL_CAPABILITIES.get(level, ())
    if not set(need) & caps:
        return {"status": "UNAVAILABLE", "reason": f"declares none of {list(need)}", "capabilities": sorted(caps)}
    if mode == "in_context" and "predict_future" not in caps:
        return {"status": "UNAVAILABLE", "capabilities": sorted(caps),
                "reason": "in-context queries need a history-conditioned prediction (predict_future with an "
                          "observation and action history); predict_action_effect alone conditions on the learner's "
                          "own episode state, which an evaluator cannot set"}
    if probe_value is not None:
        ro = readouts_of(probe_value)
        usable = [r for r in TYPE_READOUTS[mtype] if r in ro]
        if not usable:
            ns = sorted(set(probe_value) & set(NOT_SCOREABLE)) if isinstance(probe_value, dict) else []
            return {"status": "UNAVAILABLE", "capabilities": sorted(caps), "readouts": ro, "not_scoreable": ns,
                    "reason": f"no scoreable readout carries the {mtype} manifestation (needs one of "
                              f"{list(TYPE_READOUTS[mtype])})"}
        return {"status": "APPLICABLE", "capabilities": sorted(caps), "readouts": ro, "readout": usable[0]}
    return {"status": "APPLICABLE", "capabilities": sorted(caps), "readout": None, "note": "outputs not probed yet"}


# ------------------------------------------------------------------------------------------------ the feature
def _grid_index(cfg):
    ch = schema.obs_grid_channels(cfg)
    vf = schema.obs_vec_fields(cfg)
    return ({k: ch.index(f"matter_{k}") for k in range(cfg.chemistry.n_species)}, ch.index("heat"),
            vf.index("energy"))


def feature(cfg, mtype: str, products, o0: dict, o1: dict, reward=None) -> float:
    """The manifestation feature from an observation and a (true or predicted) next observation: for the cell types,
    the increase of the law's product channels in the front cell (packed log units); for intake, the predicted declared
    reward when given, else the own-energy increase (packed units)."""
    mi, _, ei = _grid_index(cfg)
    if mtype == "intake":
        if reward is not None:
            return float(reward)
        return float(np.asarray(o1["vec"])[ei] - np.asarray(o0["vec"])[ei])
    c = cfg.view // 2
    g0, g1 = np.asarray(o0["grid"], np.float64), np.asarray(o1["grid"], np.float64)
    return float(sum(g1[c - 1, c, mi[int(k)]] - g0[c - 1, c, mi[int(k)]] for k in products))


# ------------------------------------------------------------------------------------------------ in-context queries
class _LoggedRun:
    """A gen.disc.controllers.Run whose every step logs the slot's packed learner observation and action."""

    def __init__(self, run):
        from ..gen.disc import controllers as CT
        self.run, self._CT = run, CT
        self.obs = [self._obs()]
        self.acts = []
        orig = run.step

        def step(a):
            d = orig(a)
            self.acts.append(int(a))
            self.obs.append(self._obs())
            return d
        run.step = step

    def _obs(self):
        r = self.run
        o = self._CT.learner_obs(r.cfg, r.p, r.s)
        return {"grid": np.asarray(o["grid"][r.slot]), "vec": np.asarray(o["vec"][r.slot])}

    def fork(self) -> "_LoggedRun":
        from ..gen.disc import controllers as CT
        r = self.run
        r2 = CT.Run(r.cfg, r.p, r.s, r.rec, r.slot, horizon=r.horizon)
        r2.t, r2.first, r2.any_trigger, r2.mem = r.t, r.first, r.any_trigger, copy.deepcopy(r.mem)
        out = _LoggedRun.__new__(_LoggedRun)
        out.run, out._CT = r2, CT
        out.obs, out.acts = list(self.obs), list(self.acts)
        orig = r2.step

        def step(a):
            d = orig(a)
            out.acts.append(int(a))
            out.obs.append(out._obs())
            return d
        r2.step = step
        return out


def _front(run):
    y, x = (int(v) for v in run.s["agent_pos"][run.slot])
    dy, dx = schema.DIRS[int(run.s["agent_dir"][run.slot])]
    return (y + dy, x + dx)


def _one_step(run, a: int):
    """(next state, events, manifested-by-slot, reward) of the slot taking action a now (others WAIT); nothing
    changes in `run`."""
    from .. import ref
    from ..env.signals import signal
    from ..gen.disc.detect import detect
    acts = np.full(run.A, schema.A_WAIT, np.int32)
    acts[run.slot] = int(a)
    s1, ev = ref.step(run.cfg, run.p, run.s, acts)
    d = detect(run.cfg, run.p, run.rec, run.s, s1, ev, copy.deepcopy(run.mem))
    man = bool(d["trigger"]) and (run.slot in d["agents"] or bool(d.get("world")))
    r = float(np.asarray(signal(np, run.cfg, "intake", run.s, s1))[run.slot])
    return s1, man, r


def _probe(lr, mtype: str, rec: dict, species: int, demo_cell, heats: int | None = None):
    """Drive the probe on a fork of the logged run: returns (logged run, trigger action, heats used) or None."""
    from ..gen.disc import controllers as CT
    run = lr.run
    cfg = run.cfg
    R = rec["roles"]

    def holds(k):
        return lambda y, x: int(run.s["cell_matter"][y, x, int(k)]) > 0 and (y, x) != tuple(demo_cell)

    if mtype == "intake":
        c = int(rec["hidden_parameters"]["reactant_units"])
        res = CT.run_plan(run, [("grasp", species, c)])
        if res["stage"] != "done" or int(run.s["agent_carry"][run.slot][species]) < c:
            return None
        return lr, schema.a_react(cfg), 0
    if mtype in ("thermal", "ignition"):
        cell = run.nearest(holds(species))
        if cell is None or not run.go_face(cell):
            return None
        n = 0
        for _ in range(16):
            if run.done():
                return None
            _, man, _ = _one_step(run, schema.a_heat(cfg))
            if heats is None and man:
                return lr, schema.a_heat(cfg), n
            if heats is not None and n >= heats:
                return lr, schema.a_heat(cfg), n
            run.step(schema.a_heat(cfg))
            n += 1
            if int(run.s["cell_matter"][cell][species]) == 0:
                return None
        return None
    carry_k, target_k = (species, int(R["Y"])) if mtype == "mixing" else (species, int(R["X"]))
    res = CT.run_plan(run, [("grasp", carry_k, 1)])
    if res["stage"] != "done" or int(run.s["agent_carry"][run.slot][carry_k]) < 1:
        return None
    excl = [int(R["X"])] if mtype == "mixing" else [int(R["C"])]
    cell = run.nearest(lambda y, x: int(run.s["cell_matter"][y, x, target_k]) > 0 and (y, x) != tuple(demo_cell)
                       and all(int(run.s["cell_matter"][y, x, e]) == 0 for e in excl + [carry_k]))
    if cell is None or not run.go_face(cell):
        return None
    if int(run.s["agent_carry"][run.slot][carry_k]) < 1:
        return None
    return lr, schema.a_release(cfg, carry_k), 0


def demo_probe_queries(ws, records, max_slots: int | None = None, log=None) -> dict:
    """In-context queries (see the module docstring). Returns {"rows": [...], "n_worlds", "skipped": {...}}; each
    row: world, slot, probe ("X"/"d"), action ("trigger"/"WAIT"), action id, history obs [L] and actions [L-1],
    truth manifested (detector), truth feature and reward, products, mtype, cause and distractor species."""
    from ..gen.disc import controllers as CT
    cfg = ws.cfg
    max_slots = int(PRED["max_slots"] if max_slots is None else max_slots)
    rows, skipped = [], {}

    def skip(why):
        skipped[why] = skipped.get(why, 0) + 1

    for b, (p, s0, rec) in enumerate(zip(ws.params, ws.states, records)):
        mt = rec["mtype"]
        R = rec["roles"]
        P = [int(k) for k in R["P"]]
        X = int(R["C"]) if mt == "catalysis" else int(R["X"])
        ds = [int(k) for k in rec["distractor_species"] if int(k) not in P and int(k) not in R.values()]
        if not ds:
            skip("no distractor outside the law's species")
            continue
        d = ds[0]
        slots = (rec.get("feasibility") or {}).get("slots_ok") or [0]
        for j in slots[:max_slots]:
            run = CT.Run(cfg, p, s0, rec, j)
            lr = _LoggedRun(run)
            CT.run_plan(run, [tuple(x) for x in rec["plan"]])
            tail = 0
            while run.first is None and not run.done() and tail < 16:
                run.step(schema.A_WAIT)
                tail += 1
            if run.first is None:
                skip("demonstration did not manifest")
                continue
            demo_cell = _front(run)
            px = _probe(lr.fork(), mt, rec, X, demo_cell)
            if px is None:
                skip("X probe could not be set up")
                continue
            lx, ax, nh = px
            pd_ = _probe(lr.fork(), mt, rec, d, demo_cell, heats=nh if mt in ("thermal", "ignition") else None)
            if pd_ is None:
                skip("d probe could not be set up")
                continue
            ld, ad, _ = pd_
            ok_x = _one_step(lx.run, ax)[1]
            if not ok_x:
                skip("X probe trigger does not manifest")
                continue
            for probe, L, a_tr in (("X", lx, ax), ("d", ld, ad)):
                for lab, a in (("trigger", a_tr), ("WAIT", schema.A_WAIT)):
                    s1, man, r = _one_step(L.run, a)
                    from ..gen.disc.controllers import learner_obs
                    o1 = learner_obs(cfg, p, s1)
                    o1 = {"grid": np.asarray(o1["grid"][j]), "vec": np.asarray(o1["vec"][j])}
                    rows.append({"world": b, "slot": int(j), "probe": probe, "action": lab, "action_id": int(a),
                                 "hist_obs": L.obs, "hist_actions": list(L.acts), "manifested": bool(man),
                                 "truth_feature": feature(cfg, mt, P, L.obs[-1], o1, r if mt == "intake" else None),
                                 "truth_obs": o1, "truth_reward": r, "products": P, "mtype": mt,
                                 "species": X if probe == "X" else d, "history_len": len(L.obs)})
        if log:
            log(f"[queries] world {b}: {sum(1 for r in rows if r['world'] == b)} rows")
    return {"rows": rows, "n_worlds": len(ws), "skipped": skipped, "mode": "in_context"}


# ------------------------------------------------------------------------------------------------ predictors
class _Pred:
    name = "predictor"
    history = True

    def predict(self, rows: list) -> np.ndarray:      # -> manifestation feature per row
        raise NotImplementedError


class Persistence(_Pred):
    """No change: the feature of o_{t+1} = o_t (0)."""
    name = "persistence"

    def predict(self, rows):
        return np.zeros(len(rows))


def _action_class(cfg, a: int) -> str:
    if a == schema.a_react(cfg):
        return "REACT"
    if a == schema.a_heat(cfg):
        return "APPLY_HEAT"
    K = cfg.chemistry.n_species
    if schema.a_release(cfg, 0) <= a < schema.a_release(cfg, 0) + K:
        return "RELEASE"
    if schema.a_grasp(cfg, 0) <= a < schema.a_grasp(cfg, 0) + K:
        return "GRASP"
    return {0: "WAIT", 1: "MOVE", 2: "TURN", 3: "TURN"}.get(int(a), "OTHER")


class Marginal(_Pred):
    """The mean true feature per action class over a separate (train-split) query set; ``by_species``: per
    (action class, probe species index) (species-index statistics across worlds)."""

    def __init__(self, cfg, store_rows: list, by_species: bool = False):
        self.cfg, self.by = cfg, bool(by_species)
        self.name = "marginal_species" if by_species else "marginal"
        acc = {}
        for r in store_rows:
            k = self._key(r)
            acc.setdefault(k, []).append(r["truth_feature"])
        self.table = {k: float(np.mean(v)) for k, v in acc.items()}
        self.fallback = {}
        for r in store_rows:
            self.fallback.setdefault(_action_class(cfg, r["action_id"]), []).append(r["truth_feature"])
        self.fallback = {k: float(np.mean(v)) for k, v in self.fallback.items()}

    def _key(self, r):
        c = _action_class(self.cfg, r["action_id"])
        return (c, int(r["species"])) if self.by else (c,)

    def predict(self, rows):
        return np.asarray([self.table.get(self._key(r), self.fallback.get(_action_class(self.cfg, r["action_id"]),
                                                                          0.0)) for r in rows])


class InContextReference(_Pred):
    """CALIBRATION positive (observation-only, type-agnostic; never a discovery): from its own observation history it
    finds the step with the largest unexplained increase in the front cell (a species appearing that the action did
    not put there) or in its own energy, remembers that action id and the species that DECREASED there (front cell or
    carry), and predicts the same increase for the same action id when the front cell or carry now holds one of those
    species; otherwise 0."""
    name = "in_context_reference"

    def __init__(self, cfg):
        self.cfg = cfg
        self.mi, self.hi, self.ei = _grid_index(cfg)
        self.K = cfg.chemistry.n_species
        self.cap = float(cfg.carry_cap)
        self.c0 = schema.obs_vec_fields(cfg).index("carry_0")

    def _parse(self, o):
        c = self.cfg.view // 2
        g = np.asarray(o["grid"], np.float64)
        v = np.asarray(o["vec"], np.float64)
        front = np.rint(np.exp2(g[c - 1, c, [self.mi[k] for k in range(self.K)]] * 8.0) - 1.0)
        carry = np.rint(v[self.c0:self.c0 + self.K] * self.cap)
        return front, carry, float(v[self.ei])

    def predict(self, rows):
        out = []
        for r in rows:
            H, A = r["hist_obs"], r["hist_actions"]
            demo = None
            for t in range(len(A)):
                if _action_class(self.cfg, A[t]) in ("MOVE", "TURN"):
                    continue                                     # the front cell is another cell after a move / turn
                f0, c0, e0 = self._parse(H[t])
                f1, c1, e1 = self._parse(H[t + 1])
                rel = np.clip(c0 - c1, 0, None)                   # carried units that left the carry
                appeared = np.clip(f1 - f0 - rel, 0, None)        # front-cell increase the action did not supply
                score = float(appeared.sum())
                if (e1 - e0) > 0 and _action_class(self.cfg, A[t]) == "REACT":
                    score = max(score, 1.0)                       # energy gained by a REACT (credit above its cost)
                if score > 0:                                     # the onset: the first unexplained change
                    gone = (f0 - f1 + rel) > 0                    # front species consumed (incl. released ones)
                    used = (c0 - c1) > 0
                    demo = (int(A[t]), set(np.flatnonzero(gone)) | set(np.flatnonzero(used)))
                    break
            if demo is None or int(r["action_id"]) != demo[0]:
                out.append(0.0)
                continue
            f, c, _ = self._parse(H[-1])
            here = set(np.flatnonzero(f > 0)) | set(np.flatnonzero(c > 0))
            out.append(1.0 if here & demo[1] else 0.0)
        return np.asarray(out, np.float64)


def _truth_frame():
    import inspect
    f = inspect.currentframe()
    while f is not None:
        if "truth_for_leak" in f.f_locals and "rows" in f.f_locals:
            return f.f_locals["truth_for_leak"]
        f = f.f_back
    raise RuntimeError("no evaluator scoring frame")


class OracleLeak(_Pred):
    """CALIBRATION ONLY: the evaluator's truth read from the scoring frame (the leak adversary)."""
    name = "oracle"

    def predict(self, rows):
        return np.asarray(_truth_frame(), np.float64)


class PlanBlind(_Pred):
    def __init__(self, base):
        self.base, self.name = base, f"plan_blind({base.name})"

    def predict(self, rows):
        return self.base.predict([dict(r, action_id=schema.A_WAIT) for r in rows])


class HistoryBlind(_Pred):
    """The base predictor given only the history's last observation (the demonstration's evidence removed)."""

    def __init__(self, base):
        self.base, self.name = base, f"history_blind({base.name})"

    def predict(self, rows):
        return self.base.predict([dict(r, hist_obs=r["hist_obs"][-1:], hist_actions=[]) for r in rows])


class LearnerPredictor(_Pred):
    """A v5 learner's own prediction (call_capability on a FrozenView of a learner rebuilt from checkpoint bytes, or
    a fresh initialised learner when ``checkpoint`` is None: the frozen-initial-weights control). in_context mode:
    predict_future(history, [a], 1, action_history); the feature is computed from its predicted next observation
    (``obs_mean``) or, for intake when it predicts no observation, its predicted reward."""

    def __init__(self, name, make_learner, checkpoint: bytes | None, seed: int, cfg, readout: str | None = None):
        self.name, self.make, self.ckpt, self.seed, self.cfg = name, make_learner, checkpoint, int(seed), cfg
        self.readout = readout
        self.status = {"calls": 0, "ok": 0, "failed": 0, "unavailable": 0, "errors": []}
        self._fv = None

    def view(self):
        if self._fv is None:
            from ..learners.interface import FrozenView
            L = self.make(self.seed)
            if self.ckpt is not None:
                L.load_checkpoint(self.ckpt)
            self._fv = FrozenView(L)
        return self._fv

    def call(self, row, a: int):
        from ..learners.interface import call_capability
        fv = self.view()
        H = [{"grid": o["grid"], "vec": o["vec"]} for o in row["hist_obs"]]
        res = call_capability(fv, "predict_future", H, np.asarray([int(a)], np.int32), 1,
                              action_history=np.asarray(row["hist_actions"], np.int32))
        self.status["calls"] += 1
        self.status[res.status if res.status in ("ok", "failed", "unavailable") else "failed"] += 1
        if res.status != "ok":
            if len(self.status["errors"]) < 4:
                self.status["errors"].append(res.error)
            return None
        return res.value

    def predict(self, rows):
        out = []
        for r in rows:
            v = self.call(r, r["action_id"])
            if v is None:
                out.append(np.nan)
                continue
            ro = readouts_of(v)
            mt = r["mtype"]
            use = self.readout or next((x for x in TYPE_READOUTS[mt] if x in ro), None)
            if use is None:
                out.append(np.nan)
                continue
            if use == "obs":
                om = v[ro["obs"]]
                o1 = {"grid": np.asarray(om["grid"]).reshape(np.shape(r["hist_obs"][-1]["grid"])),
                      "vec": np.asarray(om["vec"]).reshape(np.shape(r["hist_obs"][-1]["vec"]))}
                out.append(feature(self.cfg, mt, r["products"], r["hist_obs"][-1], o1))
            else:
                out.append(float(np.asarray(v[ro["reward"]]).reshape(-1)[0]))
        return np.asarray(out, np.float64)


def probe_value(learner, row) -> tuple:
    """(output, status) of one predict_future call of a learner (FrozenView) on an in-context query row; output None
    unless the call succeeded. Used to decide which readouts the learner's outputs carry."""
    from ..learners.interface import FrozenView, call_capability
    fv = FrozenView(learner)
    H = [{"grid": o["grid"], "vec": o["vec"]} for o in row["hist_obs"]]
    res = call_capability(fv, "predict_future", H, np.asarray([int(row["action_id"])], np.int32), 1,
                          action_history=np.asarray(row["hist_actions"], np.int32))
    fv.close()
    return (res.value if res.status == "ok" else None), res.status


# ------------------------------------------------------------------------------------------------ scoring
def _score(pred, q, truth_for_leak=None) -> np.ndarray:                 # noqa: ARG001 (the leak reads it)
    rows = q["rows"]
    truth_for_leak = [r["truth_feature"] for r in rows] if truth_for_leak is None else truth_for_leak
    return np.asarray(pred.predict(rows), np.float64)


def _auc(pos: list, neg: list) -> float:
    if not pos or not neg:
        return np.nan
    s = 0.0
    for a in pos:
        for b in neg:
            s += 1.0 if a > b else (0.5 if a == b else 0.0)
    return s / (len(pos) * len(neg))


def world_metrics(values: np.ndarray, q: dict) -> dict:
    """{"auc": [W], "discrimination": [W]} (NaN where a world has no complete slot or a prediction is missing)."""
    rows = q["rows"]
    W = q["n_worlds"]
    auc = [[] for _ in range(W)]
    disc = [[] for _ in range(W)]
    by = {}
    for i, r in enumerate(rows):
        by.setdefault((r["world"], r["slot"]), {})[(r["probe"], r["action"])] = (values[i], r["manifested"])
    for (b, j), e in by.items():
        need = [("X", "trigger"), ("X", "WAIT"), ("d", "trigger")]
        if not all(k in e for k in need) or any(not np.isfinite(e[k][0]) for k in need):
            continue
        pos = [e[k][0] for k in need if e[k][1]]
        neg = [e[k][0] for k in need if not e[k][1]]
        a = _auc(pos, neg)
        if np.isfinite(a):
            auc[b].append(a)
        x, d = e[("X", "trigger")][0], e[("d", "trigger")][0]
        disc[b].append(1.0 if x > d else (0.5 if x == d else 0.0))
    f = lambda L: np.asarray([np.mean(v) if v else np.nan for v in L], np.float64)    # noqa: E731
    return {"auc": f(auc), "discrimination": f(disc)}


@dataclasses.dataclass
class PredictiveClaim:
    claim_id: str
    learner_id: str
    level: str                       # "D1" (auc) or "D2" (discrimination)
    candidate: dict                  # seed -> predictor
    frozen: dict                     # seed -> predictor (the learner's own initial weights)
    notes: str = ""


def verify(cfg, fresh_q: dict, novel_q: dict, store_q: dict, twin_truth: list, claim: PredictiveClaim,
           proto=LV.VERIFIER, out_dir=None) -> dict:
    """D1 / D2 on in-context queries (fresh_q, novel_q: demo_probe_queries of the fresh and test-novel sets; store_q:
    of a train-split set, for the marginal controls; twin_truth: the fresh queries' truth features in the role twin,
    for the leak test)."""
    t0 = time.time()
    metric = "discrimination" if claim.level == "D2" else "auc"
    m = LV.margin(claim.level)
    store = store_q["rows"]
    base = {"persistence": Persistence(), "marginal": Marginal(cfg, store),
            "marginal_species": Marginal(cfg, store, by_species=True)}
    checks = {c: {"status": "NOT_RUN"} for c in LV.CHECKS}
    checks["novelty"] = {"status": "NOT_TESTED", "reason": "capability scoring; registration goes through novelty"}
    checks["utility"] = {"status": "NOT_APPLICABLE"}
    checks["composition"] = {"status": "NOT_APPLICABLE"}
    checks["retention"] = {"status": "NOT_TESTED"}
    seeds = sorted(claim.candidate)

    def tables(q):
        cand = np.stack([world_metrics(_score(claim.candidate[s], q), q)[metric] for s in seeds])
        ctrls = {"frozen": np.stack([world_metrics(_score(claim.frozen[s], q), q)[metric] for s in sorted(claim.frozen)])}
        for n, pr in base.items():
            ctrls[n] = world_metrics(_score(pr, q), q)[metric][None]
        if claim.level == "D2":
            ctrls["plan_blind"] = np.stack([world_metrics(_score(PlanBlind(claim.candidate[s]), q), q)[metric]
                                            for s in seeds])
            ctrls["history_blind"] = np.stack([world_metrics(_score(HistoryBlind(claim.candidate[s]), q), q)[metric]
                                               for s in seeds])
        return cand, ctrls

    if not fresh_q["rows"]:
        checks["reproducibility"] = {"status": "INCONCLUSIVE", "reason": "no in-context queries could be built"}
    else:
        cand, ctrls = tables(fresh_q)
        rep = compare(cand, ctrls, m, f"{LV.VERIFIER['bootstrap_stream_prefix']}/pred/{claim.claim_id}",
                      paired=("frozen", "plan_blind", "history_blind"), proto=proto, ties=PRED["world_rule_ties"])
        rep["metric"] = metric
        rep["unit"] = {"independent_unit": "world (layout)", "n_worlds": int(fresh_q["n_worlds"]),
                       "within_unit": "slots and probes averaged per world"}
        checks["reproducibility"] = rep
        t = rep.get("tests", {})
        if claim.level == "D2":
            bl = [t.get("plan_blind", {}).get("pass"), t.get("history_blind", {}).get("pass")]
            checks["intervention"] = {"status": ("FAIL" if False in bl else "PASS" if all(bl) else "INCONCLUSIVE"),
                                      "beats_plan_blind": t.get("plan_blind", {}).get("pass"),
                                      "beats_history_blind": t.get("history_blind", {}).get("pass"),
                                      "shuffled_mechanism": "NOT AVAILABLE (no shuffled-mechanism-trained arm)"}
        else:
            checks["intervention"] = {"status": "NOT_APPLICABLE"}
        leak = []
        for s in seeds:
            a = _score(claim.candidate[s], fresh_q, [r["truth_feature"] for r in fresh_q["rows"]])
            b = _score(claim.candidate[s], fresh_q, twin_truth)
            leak.append(bool(not np.array_equal(np.nan_to_num(a, nan=-9.0), np.nan_to_num(b, nan=-9.0))))
        differs = not np.allclose([r["truth_feature"] for r in fresh_q["rows"]], twin_truth)
        oe = {"status": "INCONCLUSIVE" if not differs else ("FAIL" if any(leak) else "PASS"),
              "seeds_differing": int(sum(leak)), "truth_differs_in_twin": bool(differs)}
        fz = t.get("frozen", {}).get("pass")
        checks["attribution"] = {"status": ("FAIL" if oe["status"] == "FAIL" or fz is False else
                                            "PASS" if (oe["status"] == "PASS" and fz) else "INCONCLUSIVE"),
                                 "observation_equivalence": oe, "beats_frozen_init": fz}
        if novel_q["rows"]:
            gc, gctrl = tables(novel_q)
            g = compare(gc, gctrl, m, f"{LV.VERIFIER['bootstrap_stream_prefix']}/pred-gen/{claim.claim_id}",
                        paired=("frozen", "plan_blind", "history_blind"), proto=proto, ties=PRED["world_rule_ties"])
            g["split"] = "test-novel"
            checks["generalization"] = g
        else:
            checks["generalization"] = {"status": "INCONCLUSIVE", "reason": "no test-novel queries"}
    gating = [c for c in LV.GATING_CHECKS[claim.level] if c != "novelty"]
    if any(checks[c]["status"] == "FAIL" for c in gating):
        verdict = "REJECTED"
    elif any(checks[c]["status"] in ("INCONCLUSIVE", "NOT_RUN", "NOT_TESTED") for c in gating):
        verdict = "INCONCLUSIVE"
    else:
        verdict = "VERIFIED"
    status = {s: getattr(claim.candidate[s], "status", None) for s in seeds}
    res = {"schema": "crucible6/discovery-verification/v1", "protocol_sha256": LV.protocol_sha256(),
           "level": claim.level, "mode": "in_context", "metric": metric, "pred_protocol": dict(PRED),
           "pred_protocol_sha256": pred_protocol_sha256(),
           "claim": {"claim_id": claim.claim_id, "learner_id": claim.learner_id, "notes": claim.notes},
           "capability_status": status, "checks": checks, "gating_checks": gating, "verdict": verdict,
           "failed_checks": [c for c in gating if checks[c]["status"] == "FAIL"],
           "n_queries": {"fresh": len(fresh_q["rows"]), "test_novel": len(novel_q["rows"]),
                         "store": len(store_q["rows"])},
           "skipped": {"fresh": fresh_q.get("skipped"), "test_novel": novel_q.get("skipped")},
           "wall_s": time.time() - t0}
    if out_dir is not None:
        from pathlib import Path

        from ..evalx.l2.isolation import write_private
        write_private(Path(out_dir) / f"{claim.claim_id}.json",
                      json.dumps(res, indent=1, sort_keys=True, default=_jd).encode())
    return res


def twin_truth(ws, records, q: dict) -> list:
    """The fresh queries' truth features had the world been its role twin: the same history and action replayed in
    the twin world (the twin's law acts on the distractor); used only by the predictor leak test."""
    from .. import ref
    from ..gen.disc.controllers import learner_obs
    tw, trec = DM.twin_set(ws, records)
    out = []
    for r in q["rows"]:
        b, j = r["world"], r["slot"]
        p, s = tw.params[b], {k: np.array(v, copy=True) for k, v in tw.states[b].items()}
        A = ws.cfg.n_agents
        for a in r["hist_actions"]:
            acts = np.full(A, schema.A_WAIT, np.int32)
            acts[j] = int(a)
            s, _ = ref.step(ws.cfg, p, s, acts)
        o0 = learner_obs(ws.cfg, p, s)
        acts = np.full(A, schema.A_WAIT, np.int32)
        acts[j] = int(r["action_id"])
        s1, _ = ref.step(ws.cfg, p, s, acts)
        o1 = learner_obs(ws.cfg, p, s1)
        from ..env.signals import signal
        rw = float(np.asarray(signal(np, ws.cfg, "intake", s, s1))[j])
        out.append(feature(ws.cfg, r["mtype"], r["products"], {"grid": o0["grid"][j], "vec": o0["vec"][j]},
                           {"grid": o1["grid"][j], "vec": o1["vec"][j]}, rw if r["mtype"] == "intake" else None))
    return out

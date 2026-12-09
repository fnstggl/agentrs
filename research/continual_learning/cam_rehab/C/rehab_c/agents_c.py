"""REHAB-C agent conditions (learner-process side). All agents use REHAB-A's event API (cam_rehab/A/INTERFACE.md §3).

Conditions
    cam_live        existing learned CAM: REHAB-A's CamAgent, faithful schedule, betting-test authority (unchanged)
    cam_frozen      original frozen CAM: the same agent with every parameter update disabled (parameters stay at
                    their initial values; the non-parametric state — context proxy, betting tests — runs as in CAM)
    rehab           rehabilitated CAM, new learner (analytic head) enabled in U
    rehab_off       rehabilitated CAM, new learner disabled (maintained, but not in U)
    rehab_noretr    rehab with episodic retrieval disabled (no context-proxy prior: p_base = uniform)
    rehab_nogov     rehab without the operator (speed / equivalence control; not a Stage F arm)
    rex             REX-CAM (rehab_c.rex)
    retrieval, context, frozen   REHAB-A's reference conditions (unchanged)
Evaluation-only policies (set_mode {"policy": ...}; never used while learning):
    ordinary        the policy as it would act (authority from the betting test)
    learned         LCL's pi_L at full authority (what the betting test would grant at most; a measurement only)
    param_init      the ordinary policy with ALL parametric knowledge replaced by its initial state (network weights
                    and, for rehab, the analytic head), non-parametric state (context memory, betting state) as trained
"""
from __future__ import annotations

import copy
import io
import math
import os
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from camlive_c8db8c48a.predict.lcl import tilt
from camrehab.agents import BaseAgent, CamAgent, View, make_agent
from camrehab.store import make_inputs

from .rehab import AnalyticHeadC, Frozen, GovernorC, GrowList, RehabConfig, RehabLearner


def _nbytes(o: Any) -> int:
    if isinstance(o, torch.Tensor):
        return o.numel() * o.element_size()
    if isinstance(o, np.ndarray):
        return int(o.nbytes)
    if isinstance(o, dict):
        return sum(_nbytes(v) for v in o.values())
    if isinstance(o, (list, tuple)):
        return sum(_nbytes(v) for v in o)
    return 0


def record_bytes(recs) -> int:
    n = 0
    for r in recs:
        for f in ("items", "kinds", "times", "cands", "mu", "goal", "obs_before", "obs_next"):
            v = getattr(r, f, None)
            if isinstance(v, np.ndarray):
                n += v.nbytes
    return n


class CamC(CamAgent):
    """REHAB-A's CamAgent + the evaluation-only param_init policy + drift / authority / resource diagnostics."""

    def __init__(self, condition: str = "cam_live", sched_cfg: Optional[dict] = None, **kw):
        sc = dict(sched_cfg or {})
        if condition == "cam_frozen":
            sc["learn"] = False
        super().__init__(condition="cam_live", sched_cfg=sc, **kw)
        self.condition = condition
        self.model_init = copy.deepcopy(self.model)
        for p in self.model_init.parameters():
            p.requires_grad_(False)
        self.eval_policy = "ordinary"

    # ---- scores (U) ----------------------------------------------------------------------------------------------
    def _param_init_mode(self) -> bool:
        return (not self.learning) and getattr(self, "eval_policy", "ordinary") == "param_init"

    @torch.no_grad()
    def _base_scores(self, model, views) -> Dict[str, torch.Tensor]:
        was = model.training
        model.eval()
        try:
            o = model.decide_forward(make_inputs(views))
        finally:
            model.train(was)
        q = torch.sigmoid(o.q_logit)
        pv = torch.sigmoid(o.ver_logit)
        U = self.lcl_c.w_obj * q.mean(-1) + (self.lcl_c.w_ver * pv if "lcl_verified" not in model.removed else 0)
        return {"q": q, "pv": pv, "ver_logit": o.ver_logit, "U": U, "phi": o.phi[:, :, 0], "z": o.z}

    def _scores(self, views: List[View]) -> Dict[str, torch.Tensor]:
        return self._base_scores(self.model_init if self._param_init_mode() else self.model, views)

    # ---- diagnostics ---------------------------------------------------------------------------------------------
    def drift(self, _=None) -> dict:
        init = self.model.init_state()
        by: Dict[str, float] = {}
        for n, p in self.model.named_parameters():
            g = self.model.module_group_of(n)
            by[g] = by.get(g, 0.0) + float((p.detach().double() - init[n].double()).pow(2).sum())
        tot = math.sqrt(sum(by.values()))
        return {"total": tot, **{k: math.sqrt(v) for k, v in by.items()}}

    def authority(self, _=None) -> dict:
        d = [r for r in self.decisions if r.get("learning")]
        if not d:
            return {"n": 0}
        a = np.array([r["alpha"] for r in d])
        return {"n": len(d), "alpha_mean": float(a.mean()), "alpha_pos_frac": float((a > 0).mean()),
                "alpha_last100_pos_frac": float((a[-100:] > 0).mean()), "alpha_last": float(a[-1])}

    def resources(self, _=None) -> dict:
        n_train = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        n_all = sum(p.numel() for p in self.model.parameters())
        params = sum(p.numel() * p.element_size() for p in self.model.parameters())
        opt = sum(_nbytes(o.state_dict()["state"]) for o in self.learner.optimizers.values())
        store = record_bytes(self.store.records.values())
        anchors = _nbytes(self.learner.anchors.refs)
        mem = 4 * (len(self.ctx.keys) * 13 + len(self.retr.keys) * 13)
        return {"trainable_params": int(n_train), "params": int(n_all), "bytes_params": int(params),
                "bytes_optimizer": int(opt), "bytes_experience_store": int(store), "bytes_anchors": int(anchors),
                "bytes_context_retrieval_memory": int(mem),
                "bytes_frozen_proxy": int(sum(b.numel() * b.element_size() for n, b in self.model.named_buffers()
                                              if n.startswith("proxy_")))}

    def weights_npz(self, path: str) -> dict:
        arrs = {n: p.detach().numpy().copy() for n, p in self.model.named_parameters()}
        tmp = path + ".tmp.npz"
        np.savez(tmp, **arrs)
        os.replace(tmp, path)
        return {"saved": path, "n": len(arrs)}

    def weights_sha(self) -> str:
        import hashlib
        h = hashlib.sha256()
        for n, p in self.model.named_parameters():
            h.update(n.encode() + p.detach().contiguous().numpy().tobytes())
        return h.hexdigest()[:16]

    def diagnostics(self, _=None) -> dict:
        d = super().diagnostics()
        d.update(drift=self.drift(), authority=self.authority(), weights_sha=self.weights_sha())
        return d


class RehabAgent(CamC):
    """Rehabilitated CAM (see rehab_c/rehab.py)."""

    def __init__(self, condition: str = "rehab", rehab_cfg: Optional[dict] = None, **kw):
        rc = RehabConfig(**(rehab_cfg or {}))
        if condition == "rehab_off":
            rc.use_analytic = False
        if condition == "rehab_noretr":
            rc.no_context_prior = True
        if condition == "rehab_nogov":
            rc.governed = False
        self.rc = rc
        super().__init__(condition="cam_live", **kw)
        self.condition = condition
        # swap in the rehabilitated learner (same model / store / schedule configuration, fresh optimisers)
        old = self.learner
        self.learner = RehabLearner(self.model, self.store, old.cfg, rc)
        self.learner.run_id = old.run_id
        self.analytic = AnalyticHeadC(self.model, "v0") if rc.analytic else None
        self.analytic_init = self.analytic
        self.archive = GrowList()                     # (record, targets) of completed training episodes
        self.ep_track: Dict[str, dict] = {}
        self.rev_log: List[dict] = []
        self.learner.after_promotion = self._reversion
        self.gov = None
        if rc.governed:
            self.gov = GovernorC(self, {
                "analytic": (lambda: Frozen(self.analytic, self.analytic.version) if self.analytic else None,
                             lambda v: setattr(self, "analytic", v.obj if v is not None else None),
                             lambda: self.analytic.digest_view() if self.analytic else None),
                "analytic_stats": (lambda: {c: copy.deepcopy(h.blocks) for c, h in self.analytic.heads.items()}
                                   if self.analytic else None, self._set_stats, None),
                "archive": (lambda: self.archive, lambda v: setattr(self, "archive", v), lambda: repr(self.archive)),
                "ep_track": (lambda: copy.deepcopy(self.ep_track), lambda v: setattr(self, "ep_track", v), None),
                "trackers": (lambda: {k: t.state_dict() for k, t in self.learner.trackers.items()},
                             self._set_trackers, None),
                "lineage": (lambda: copy.deepcopy({"caps": self.learner.lineage.caps, "best": self.learner.lineage.best,
                                                   "events": self.learner.lineage.events,
                                                   "head": self.learner.lineage.head}),
                            self._set_lineage, lambda: {"head": self.learner.lineage.head,
                                                        "best": self.learner.lineage.best}),
                "lineage_state": (lambda: self.learner.lineage_state,
                                  lambda v: setattr(self.learner, "lineage_state", v),
                                  lambda: repr(self.learner.lineage_state)),
            })

    # ---- governed-state setters (operator rollback) -----------------------------------------------------------------
    def _set_stats(self, v):
        if v is None or self.analytic is None:
            return
        for c, h in self.analytic.heads.items():
            h.blocks = copy.deepcopy(v[c])
            h._materialise()

    def _set_trackers(self, v):
        for k, s in v.items():
            t = self.learner.trackers[k]
            t.Lam = np.asarray(s["Lam"], np.float64).copy()
            t.absorbed = set(s["absorbed"])
            if hasattr(t, "_Sigma"):
                t._Sigma = None

    def _set_lineage(self, v):
        L = self.learner.lineage
        L.caps, L.best, L.events, L.head = v["caps"], v["best"], v["events"], v["head"]

    # ---- scores ------------------------------------------------------------------------------------------------------
    def _scores(self, views):
        init = self._param_init_mode()
        s = self._base_scores(self.model_init if init else self.model, views)
        if self.rc.use_analytic and self.analytic is not None:
            B, N = s["U"].shape
            if init:                     # the analytic head at its initial state = its prior mean (0 for G)
                g = np.zeros((B, N))
            else:
                phi = self.analytic.snap.phi(views)                      # [B, N, F] frozen versioned features
                g = np.clip(self.analytic.predict(phi.reshape(B * N, -1), "G")[0], 0.0, 1.0).reshape(B, N)
            s["G_hat"] = torch.tensor(g, dtype=s["U"].dtype)
            s["U"] = (2.0 / 3.0) * (s["U"] + s["G_hat"])
        return s

    def p_ctx(self, obs, cands, goal):
        if self.rc.no_context_prior:
            N = len(cands)
            return torch.ones(N, dtype=torch.float64) / N
        return super().p_ctx(obs, cands, goal)

    # ---- episode tracking -> analytic head (verified targets only) ------------------------------------------------
    def begin_episode(self, info):
        super().begin_episode(info)
        if self.learning:
            self.ep_track[self.ep.id] = {"keys": [], "out": {}, "ended": False}

    def _after_decide(self, view, cands, a, mu, pol):
        super()._after_decide(view, cands, a, mu, pol)
        if self.learning and self.ep.id in self.ep_track:
            self.ep_track[self.ep.id]["keys"].append(f"{self.ep.id}:{self.ep.t}")

    def _on_verified(self, key, e, info):
        super()._on_verified(key, e, info)
        tr = self.ep_track.get(e["episode_id"])
        if tr is not None:
            tr["out"][key] = {"r_obj": float(e["r_obj"]), "progress": float(e["progress"])}
            self._maybe_complete(e["episode_id"])

    def end_episode(self, info):
        super().end_episode(info)
        if self.learning and self.ep is not None and self.ep.id in self.ep_track:
            self.ep_track[self.ep.id]["ended"] = True
            self._maybe_complete(self.ep.id)

    def _maybe_complete(self, ep_id: str) -> None:
        tr = self.ep_track.get(ep_id)
        if tr is None or not tr["ended"] or any(k not in tr["out"] for k in tr["keys"]):
            return
        del self.ep_track[ep_id]
        recs = [self.store.records.get(k) for k in tr["keys"]]
        if not recs or any(r is None or r.obs_next is None for r in recs):
            return
        g = self.learner.cfg.gamma
        r_obj = [tr["out"][k]["r_obj"] for k in tr["keys"]]
        G = [sum(g ** (k - t) * r_obj[k] for k in range(t, len(r_obj))) for t in range(len(r_obj))]
        prog = [tr["out"][k]["progress"] for k in tr["keys"]]
        for r, gg, pp in zip(recs, G, prog):
            if len(self.archive) < self.rc.archive_max:
                self.archive.append((r, {"progress": pp, "G": gg}), r.exp_id)
        train = [i for i, r in enumerate(recs) if not r.is_val]
        if self.analytic is not None and train:
            self.analytic.snap.check()
            phi = self.analytic.snap.phi([recs[i] for i in train], only_chosen=True)[:, 0]
            self.analytic.update(phi, {"progress": np.array([prog[i] for i in train]),
                                       "G": np.array([G[i] for i in train])})

    # ---- re-versioning at a granted promotion (exact backfill; held-out check) -------------------------------------
    def _reversion(self) -> dict:
        if self.analytic is None or not self.rc.reversion:
            return {"attempted": False}
        rows = self.archive.items
        tr = [(r, y) for r, y in rows if not r.is_val]
        va = [(r, y) for r, y in rows if r.is_val]
        out = {"attempted": True, "n_train": len(tr), "n_val": len(va), "old": self.analytic.version}
        if len(va) < 8 or len(tr) < 16:
            out.update(accepted=False, why="too few archived rows")
            self.learner.counters["reversions_refused"] += 1
            self.rev_log.append(out)
            return out
        cand = AnalyticHeadC(self.model, f"v{len(self.analytic.versions) + len(self.analytic.archived)}")
        phi_tr = cand.snap.phi([r for r, _ in tr], only_chosen=True)[:, 0]
        cand.update(phi_tr, {c: np.array([y[c] for _, y in tr]) for c in cand.COLS})
        yv = {c: np.array([y[c] for _, y in va]) for c in cand.COLS}
        ll_new = cand.loglik(cand.snap.phi([r for r, _ in va], only_chosen=True)[:, 0], yv)
        self.analytic.snap.check()
        ll_old = self.analytic.loglik(self.analytic.snap.phi([r for r, _ in va], only_chosen=True)[:, 0], yv)
        ok = float(ll_new.mean()) >= float(ll_old.mean())
        out.update(ll_old=float(ll_old.mean()), ll_new=float(ll_new.mean()), accepted=ok, new=cand.version)
        if ok:
            cand.archived = self.analytic.archived + [{"version": self.analytic.version,
                                                        "stats": {c: h.blocks for c, h in self.analytic.heads.items()},
                                                        "versions": self.analytic.versions}]
            cand.versions = self.analytic.versions + cand.versions
            self.analytic = cand
            self.learner.counters["reversions"] += 1
        else:
            self.learner.counters["reversions_refused"] += 1
        self.rev_log.append(out)
        return out

    # ---- diagnostics / resources -----------------------------------------------------------------------------------
    def diagnostics(self, _=None) -> dict:
        d = super().diagnostics()
        L = self.learner
        gl = L.gate_log
        d["gate"] = {"n": len(gl), "applied": int(sum(1 for g in gl if g.get("applied"))),
                     "skipped": int(sum(1 for g in gl if not g.get("applied"))),
                     "per_decision_skipped": int(sum(1 for g in gl if not g.get("applied") and "per-decision" in g["trigger"])),
                     "per_decision_n": int(sum(1 for g in gl if "per-decision" in g["trigger"]))}
        d["analytic"] = self.analytic.state_summary() if self.analytic else None
        d["reversions"] = self.rev_log[-20:]
        d["lineage"] = {"caps": len(L.lineage.caps), "events": len(L.lineage.events),
                        "refused": L.counters.get("lineage_refused", 0)}
        if self.gov is not None:
            d["operator"] = dict(self.gov.op.stats)
        return d

    def resources(self, _=None) -> dict:
        r = super().resources()
        if self.analytic is not None:
            r["bytes_analytic_stats"] = int(sum(_nbytes(h.blocks) + _nbytes(h.post) for h in self.analytic.heads.values())
                                            + sum(_nbytes(a["stats"]) for a in self.analytic.archived))
            r["bytes_analytic_snapshot"] = int(sum(p.numel() * p.element_size() for p in self.analytic.snap.parameters())
                                               + sum(b.numel() * b.element_size() for b in self.analytic.snap.buffers()))
        r["bytes_archive"] = int(record_bytes([x[0] for x in self.archive.items]) + 16 * len(self.archive))
        r["bytes_evidence_trackers"] = int(sum(t.Lam.nbytes for t in self.learner.trackers.values()))
        r["bytes_reference_snapshot"] = int(sum(p.numel() * p.element_size() for p in self.learner.ref.obj.parameters()))
        r["bytes_lineage_promoted_state"] = 0 if self.learner.lineage_state is None else int(
            _nbytes(self.learner.lineage_state.obj["model"]) + _nbytes(
                [o["state"] for o in self.learner.lineage_state.obj["opt"].values()]))
        return r

    def op_log(self, path: str) -> dict:
        """Write the operator's hash-chained audit log (JSON lines) and verify the chain."""
        import json
        from rehab_b.operator import verify_log
        if self.gov is None:
            return {"governed": False}
        ok, n = verify_log(self.gov.op.log)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            for e in self.gov.op.log:
                f.write(json.dumps(e, sort_keys=True, default=str) + "\n")
        os.replace(tmp, path)
        return {"chain_ok": ok, "entries": n, "stats": dict(self.gov.op.stats)}


class RetrievalC:
    """Resource accounting for REHAB-A's RetrievalAgent (behaviour unchanged)."""

    @staticmethod
    def resources(agent, _=None) -> dict:
        return {"trainable_params": 0, "memory_rows": len(agent.retr.keys),
                "bytes_context_retrieval_memory": 4 * (len(agent.ctx.keys) * 13 + len(agent.retr.keys) * 13)}


def make_agent_c(condition: str, **kw):
    if condition == "retrieval":
        ag = make_agent(condition, **kw)
        ag.resources = lambda _=None, ag=ag: RetrievalC.resources(ag)
        return ag
    if condition in ("cam_live", "cam_frozen"):
        return CamC(condition=condition, **kw)
    if condition in ("rehab", "rehab_off", "rehab_noretr", "rehab_nogov"):
        return RehabAgent(condition=condition, **kw)
    if condition in ("rex", "rex_c0"):
        from .rex import RexAgent
        return RexAgent(condition=condition, **kw)
    if condition in ("mech", "mech_gated"):
        from .mechagent import MechAgent
        return MechAgent(condition=condition, **kw)
    return make_agent(condition, **kw)

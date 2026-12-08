"""Driver: CAM Live's learning schedule on the research copy, run raw (as CAM), in bypass-census mode, or governed by
the unified learning operator, with evidence-aware update policies and per-update held-out measurement.

Schedule per decision (CAM Live, audit §2.4 / §4 and §11.2):
  1. the decision is recorded (outcomes pending); outcomes mature ``delay`` decisions later;
  2. each newly matured record: fast Bayesian update (FastBeliefState), consequence head-only refresh (own AdamW);
  3. ``lcl_steps_per_decision`` per-decision LCL steps (``run_providers(["lcl"])``: no retention term);
  4. when >= 4 matured outcomes are queued: one frequent update (world, lcl, fast_prior, retention providers on the
     queue + replay), then the meta-learner's functional policy write (policy head + trunk), then EMA (if enabled);
  5. at the end of each family block: anchors (reference b, z_chosen) for the retention provider.
The behaviour policy is uniform over candidates (live alpha = 0: learned weights never choose actions).
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

from .camsim import (CamConfig, CamLearner, RehabWorld, WorldConfig, eval_panel, gather_chosen, to_batch,
                     to_batch_rows)
from .evidence import (BOOTSTRAPPED, NEAR_ZERO, VERIFIED, EvidenceTracker, UpdatePolicy, bernoulli_information,
                       classify_targets, update_class)
from .operator import BypassError, FnValidator, LearningOperator, StateRegistry, Verdict

CAM_GOVERNED = ("frequent", "per_decision")     # the only paths CAM's learner logs, clips and balances (audit §4)


# =====================================================================================================================
# Operator wiring for the research copy
# =====================================================================================================================
def build_registry(L: CamLearner, extra_aux: Optional[Dict[str, Any]] = None) -> StateRegistry:
    R = StateRegistry()
    R.add_module("model", lambda: L.model)
    if L.ema is not None:
        R.add_module("ema", lambda: L.ema.target["model"])
    R.add_optimizer("experiential", lambda: L.optimizers["experiential"])
    R.add_optimizer("heads", lambda: L.optimizers["heads"])
    R.add_optimizer("refresh", lambda: L.refresh_opt)
    R.add_aux("fast", L.fast.state_dict, L.fast.load_state_dict)
    R.add_aux("sched", lambda: dict(L.sched_step), lambda v: setattr(L, "sched_step", dict(v)))
    R.add_aux("counters", lambda: dict(L.counters), lambda v: setattr(L, "counters", dict(v)))
    R.add_aux("anchors", lambda: {"refs": {int(i): d for i, d in L.anchors.items()},
                                  "family": {int(i): int(f) for i, f in L.anchor_family.items()},
                                  "scale": dict(L.anchor_scale)},
              lambda v: (setattr(L, "anchors", {int(i): dict(d) for i, d in v["refs"].items()}),
                         setattr(L, "anchor_family", {int(i): int(f) for i, f in v["family"].items()}),
                         setattr(L, "anchor_scale", dict(v["scale"]))))
    R.add_rng("learner_rng", L.rng)
    R.add_rng("anchor_gen", L.anchor_gen)
    R.add_rng("torch", "torch")
    R.add_rng("python", "python", sealed=False)
    R.add_rng("numpy", "numpy", sealed=False)
    for k, (g, s) in (extra_aux or {}).items():
        R.add_aux(k, g, s)
    return R


LEARNER_WRITES = ("param:model.*", "opt:experiential:*", "opt:heads:*", "aux:sched", "aux:counters",
                  "rng:learner_rng", "rng:anchor_gen", "aux:evidence")


def declare_cam_pathways(op: LearningOperator, validators: Optional[Dict[str, Sequence]] = None) -> None:
    v = validators or {}
    op.declare("frequent", LEARNER_WRITES + ("buffer:model.normaliser.*",), v.get("frequent", ()),
               "matured-outcome frequent update (credit/learner.py _frequent_update)")
    op.declare("per_decision", LEARNER_WRITES + ("buffer:model.normaliser.*",), v.get("per_decision", ()),
               "per-decision run_providers(['lcl']) steps")
    op.declare("consequence_refresh", ("param:model.consequence.*", "opt:refresh:*", "rng:learner_rng", "aux:counters"),
               v.get("consequence_refresh", ()), "ConsequenceRefresher head-only AdamW")
    op.declare("meta_policy", ("param:model.policy.*", "param:model.base.trunk.*", "aux:counters"),
               v.get("meta_policy", ()), "meta-learner functional write (AdaptableSubset.write)")
    op.declare("ema", ("param:ema.*", "buffer:ema.*", "aux:counters"), v.get("ema", ()), "EMATarget.update")
    op.declare("fast", ("aux:fast", "aux:counters"), v.get("fast", ()), "FastBeliefState.update")
    op.declare("anchor_add", ("aux:anchors",), v.get("anchor_add", ()), "AnchorSet.add")
    op.declare("analytic", ("aux:analytic",), v.get("analytic", ()), "versioned analytic head update")
    op.declare("warm_start", ("param:*", "buffer:*", "opt:*", "aux:fast", "aux:sched"), v.get("warm_start", ()),
               "warm start from the previous run's checkpoint")
    op.declare("restore", ("param:*", "buffer:*", "opt:*", "aux:*", "rng:*"), v.get("restore", ()),
               "promotion rollback / full-state restore (moments included)")


# =====================================================================================================================
# Simulation
# =====================================================================================================================
class Sim:
    def __init__(self, learner: CamLearner, world: RehabWorld, seed: int, *, mode: str = "raw",
                 policy: Optional[UpdatePolicy] = None, panel: Optional[Dict[str, np.ndarray]] = None,
                 per_update_eval: bool = False, log_path: Optional[str] = None, ref_snapshot: Any = None,
                 validate_every: int = 0, keep_log: bool = True):
        assert mode in ("raw", "census", "governed")
        self.L, self.W, self.seed, self.mode = learner, world, seed, mode
        self.policy = policy or UpdatePolicy("cam")
        self.rng = np.random.default_rng(50_000 + seed)            # the world's sampling (not learner state)
        self.panel = panel
        self.per_update_eval = per_update_eval
        self.ref = ref_snapshot                                      # frozen reference features for information
        F = learner.model.cfg.n_features
        self.trackers = {"world": EvidenceTracker(F), "lcl": EvidenceTracker(F)}
        self.pending: Dict[int, Dict[str, float]] = {}
        self.queue: List[int] = []
        self.episode: List[Dict] = []
        self.ep_id = 0
        self.n_decisions = 0
        self.updates: List[Dict[str, Any]] = []
        self.census: Dict[str, Dict[str, Any]] = {}
        self.validate_every = validate_every
        self.last_eval: Optional[Dict[str, Any]] = None
        self.op: Optional[LearningOperator] = None
        if mode != "raw":
            extra = {"evidence": (lambda: {k: t.state_dict() for k, t in self.trackers.items()},
                                  lambda v: [self.trackers[k].load_state_dict(s) for k, s in v.items()])}
            self.op = LearningOperator(build_registry(learner, extra), log_path, keep_log=keep_log)
            declare_cam_pathways(self.op)
        if panel is not None and per_update_eval:
            self.last_eval = self._eval()

    # ---------------------------------------------------------------------------------------------- dispatch
    def call(self, pathway: str, fn: Callable, *a: Any, evidence: Optional[Dict] = None, **kw: Any) -> Any:
        if self.mode == "raw":
            return fn(*a, **kw)
        if self.mode == "governed" or pathway in CAM_GOVERNED:
            if self.mode == "census":
                self._census_check(f"before {pathway}")
            tx = self.op.apply(pathway, fn, *a, evidence=evidence, **kw)
            return tx.result
        out = fn(*a, **kw)                                          # census mode: the pathway runs as in CAM
        self._census_check(pathway)
        return out

    def _census_check(self, label: str) -> None:
        try:
            self.op.verify_sealed(label)
        except BypassError as e:
            c = self.census.setdefault(label, {"detections": 0, "entries": set()})
            c["detections"] += 1
            c["entries"].update(k.split(".")[0] + "." + k.split(".")[1] if k.startswith("param:") and "." in k
                                else k.split(":")[0] + ":" + k.split(":")[1] for k in e.changed)
            self.op.adopt(f"census: {label}")

    # ---------------------------------------------------------------------------------------------- evaluation
    def _eval(self) -> Dict[str, Any]:
        if self.op is not None and self.mode == "governed":
            with self.op.guard("panel evaluation"):
                r = eval_panel(self.L.model, self.panel)
        else:
            r = eval_panel(self.L.model, self.panel)
        r.pop("phi", None)
        return r

    def _record_update(self, row: Dict[str, Any]) -> None:
        if self.per_update_eval and self.panel is not None and row.get("changed_params", True):
            new = self._eval()
            row["d_kl"] = new["kl"] - self.last_eval["kl"]
            row["d_regret"] = new["regret"] - self.last_eval["regret"]
            row["d_value_agree"] = new["value_top1_agree"] - self.last_eval["value_top1_agree"]
            row["kl_after"] = new["kl"]
            self.last_eval = new
        self.updates.append(row)

    # ---------------------------------------------------------------------------------------------- evidence step
    def _ref_s(self, kind: str, rows: Sequence[int]):
        """(s = phi_ref^T Sigma phi_ref per target, phi_ref) on the frozen reference features."""
        if self.ref is None or not rows:
            return np.ones(len(rows)), None
        b = to_batch([self.L.store[i] for i in rows])
        phi = self.ref(b).double().numpy()[np.arange(len(rows)), b["chosen"].numpy()]
        return self.trackers[kind].s(phi), phi

    def _evidence(self, outs: Dict[str, Any]) -> Dict[str, Any]:
        evs, per = [], {}
        for kind in ("world", "lcl"):
            o = outs.get(kind)
            if o is None or o.loss is None:
                continue
            s, phi = self._ref_s(kind, o.rows)
            ev = classify_targets(o.targets, s, self.policy.tau)
            per[kind] = (ev, phi, o)
            evs.append(ev)
        if not evs:
            return {"per": per, "info": np.zeros(0), "cls": []}
        return {"per": per, "info": np.concatenate([e.info for e in evs]), "cls": sum([e.cls for e in evs], [])}

    def _absorb(self, per: Dict[str, Any]) -> None:
        for kind, (ev, phi, o) in per.items():
            if phi is None:
                continue
            keep = list(range(len(o.rows)))
            if kind == "lcl":
                keep = [i for i in keep if o.targets["final"][i]]
            if keep:
                self.trackers[kind].absorb([o.rows[i] for i in keep], phi[keep], ev.p_verified[keep])

    def _evidence_step(self, providers: Sequence[str], batch: Optional[Dict[str, Any]], pathway: str) -> Dict[str, Any]:
        L, pol = self.L, self.policy
        L.model.train()
        outs = L.forward_providers(providers, batch)
        evd = self._evidence(outs)
        info = evd["info"]
        info_mean = float(info.mean()) if info.size else 0.0
        from .evidence import TargetEvidence
        ev_all = TargetEvidence(info, evd["cls"], np.zeros(len(info)), np.zeros(len(info)), np.zeros(len(info)))
        ucls = update_class(ev_all, pol.tau) if info.size else NEAR_ZERO
        if pathway == "per_decision" and ucls == NEAR_ZERO and any(c == BOOTSTRAPPED for c in evd["cls"]):
            ucls = BOOTSTRAPPED
        weights = None
        if pol.name == "weight_targets":
            weights = {}
            for kind, (ev, _, o) in evd["per"].items():
                m = float(ev.info.mean())
                weights[kind] = torch.as_tensor(ev.info / m if m > 0 else np.ones(len(ev.info)), dtype=torch.float32)
        if pol.name == "gate_info" and info_mean < pol.tau:
            dec = pol.decide(info_mean, 0.0, pathway)
            grads, gnorm = {}, 0.0
        else:
            grads = L.grads_from(outs, weights)
            gnorm = math.sqrt(sum(float(g.double().pow(2).sum()) for gs in grads.values() for g in gs if g is not None))
            dec = pol.decide(info_mean, gnorm, pathway)
        row = {"decision": self.n_decisions, "pathway": pathway, "providers": list(providers), "class": ucls,
               "info_mean": info_mean, "info_sum": float(info.sum()) if info.size else 0.0,
               "n_targets": int(info.size), "n_verified": evd["cls"].count(VERIFIED),
               "n_bootstrapped": evd["cls"].count(BOOTSTRAPPED), "n_near_zero": evd["cls"].count(NEAR_ZERO),
               "grad_norm": gnorm, "applied": bool(dec["apply"]) and bool(grads), "lr_scale": dec["lr_scale"],
               "why": dec["why"],
               "y_mean": float(np.mean([o.metrics.get("y_mean", np.nan) for o in outs.values() if "y_mean" in o.metrics]))
               if any("y_mean" in o.metrics for o in outs.values()) else None}
        if row["applied"]:
            s = dec["lr_scale"]
            res = L.apply_grads(grads, lr_scale={"experiential": s, "heads": s})
            row["delta_exp"], row["delta_heads"] = res["delta"].get("experiential", 0.0), res["delta"].get("heads", 0.0)
            L.counters["frequent"] += 1
            self._absorb(evd["per"])
        else:
            row["delta_exp"] = row["delta_heads"] = 0.0
        if pathway == "per_decision":
            L.counters["per_decision"] += 1
        return row

    def _matured_step(self, queue: Sequence[int]) -> Dict[str, Any]:
        """The frequent update on matured outcomes: the replay sample is drawn INSIDE the pathway (it consumes the
        learner's RNG, which is learner state), as CAM's _frequent_update does (credit/learner.py:1413)."""
        L, c = self.L, self.L.cfg
        train = [j for j in range(len(L.store)) if L.store[j].get("matured") and not L.store[j]["validation"]]
        qs = set(queue)
        rep = [j for j in train if j not in qs]
        k = max(0, c.batch_size - len(queue))
        rows = list(queue) + ([rep[i] for i in L.rng.sample(range(len(rep)), min(k, len(rep)))] if rep else [])
        batch = to_batch_rows(L.store, rows)
        provs = ["world", "lcl", "fast_prior"] + (["retention"] if L.anchors else [])
        return self._evidence_step(provs, batch, "frequent")

    # ---------------------------------------------------------------------------------------------- one decision
    def _next_record(self, family: int) -> Dict:
        if not self.episode:
            self.episode = self.W.episode(self.rng, family, self.ep_id)
            self.ep_id += 1
        return self.episode.pop(0)

    def decision(self, family: int) -> None:
        L, c = self.L, self.L.cfg
        rec = self._next_record(family)
        idx = len(L.store)
        self.pending[idx] = {"y_out": rec["y_out"], "y_real": rec["y_real"], "r_obj": rec["r_obj"]}
        pub = dict(rec, y_out=0.0, y_real=0.0, r_obj=0.0, matured=False, validation=(idx % 8 == 7))
        L.store.append(pub)
        self.n_decisions += 1
        newly = [j for j in list(self.pending) if j <= idx - self.W.cfg.delay]
        for j in newly:
            L.store[j].update(self.pending.pop(j), matured=True)
        val = [j for j in range(len(L.store)) if L.store[j].get("validation") and L.store[j].get("matured")][-16:]
        for j in newly:
            self.call("fast", L.fast_update, [j])
            if not L.store[j]["validation"]:
                r = self.call("consequence_refresh", L.consequence_refresh, j, val)
                # the consequence head reads detached z: it cannot change the evaluated heads (no eval needed)
                self.updates.append({"decision": self.n_decisions, "pathway": "consequence_refresh", "class": "other",
                                     "reverted": bool((r or {}).get("reverted", False))})
                self.queue.append(j)
        if self.policy.name != "verified_only":
            for _ in range(c.lcl_steps_per_decision):
                row = self.call("per_decision", self._evidence_step, ["lcl"], None, "per_decision")
                row["changed_params"] = row["applied"]
                self._record_update(row)
        if len(self.queue) >= 4:
            row = self.call("frequent", self._matured_step, list(self.queue))
            row["changed_params"] = row["applied"]
            self._record_update(row)
            self.call("meta_policy", L.meta_policy_update, list(self.queue))
            self._record_update({"decision": self.n_decisions, "pathway": "meta_policy", "class": "other"})
            if L.ema is not None:
                self.call("ema", L.ema_update)
            self.queue = []
        if self.validate_every and self.n_decisions % self.validate_every == 0 and val:
            self._validation_pass(val)

    def _validation_pass(self, val: Sequence[int]) -> None:
        """CAM computes provider losses on validation records with gradients in its slow-step guard
        (credit/learner.py _running_state doc): the KindNormaliser buffer is written as a side effect."""
        b = to_batch_rows(self.L.store, list(val))
        self.L.model.train()
        if self.mode == "governed":                   # the fix: validation never builds a graph, inside a guard
            with self.op.guard("validation pass"), torch.no_grad():
                self.L.world_loss(b)
            return
        out = self.L.world_loss(b)                    # graph built (requires grad) -> normaliser.update
        del out
        if self.mode == "census":
            self._census_check("validation loss with gradients (side effect)")

    def end_family(self, family: int, n: int = 16) -> None:
        L = self.L
        idx = [j for j in range(len(L.store)) if L.store[j]["family"] == family and L.store[j].get("matured")][-n:]
        self.call("anchor_add", L.add_anchors, idx, family)

    def run(self, schedule: Sequence[int], block: int, on_block_end: Optional[Callable] = None) -> None:
        """schedule: families in order; each runs ``block`` decisions; anchors at each block end."""
        for bi, fam in enumerate(schedule):
            for _ in range(block):
                self.decision(fam)
            self.end_family(fam)
            if on_block_end is not None:
                on_block_end(bi, fam)


def summarise_updates(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Per update class: count, applied, mean / median d_kl (held-out verified prediction change, negative =
    better), fraction improving, share of summed experiential step length."""
    out: Dict[str, Any] = {}
    tot_step = sum(r.get("delta_exp", 0.0) or 0.0 for r in rows)
    for cls in (VERIFIED, BOOTSTRAPPED, NEAR_ZERO, "other"):
        rs = [r for r in rows if r.get("class") == cls]
        app = [r for r in rs if r.get("applied", True) and "d_kl" in r]
        d = np.array([r["d_kl"] for r in app]) if app else np.zeros(0)
        out[cls] = {"n": len(rs), "n_applied": len([r for r in rs if r.get("applied", True)]),
                    "d_kl_mean": float(d.mean()) if d.size else None, "d_kl_median": float(np.median(d)) if d.size else None,
                    "d_kl_sum": float(d.sum()) if d.size else 0.0,
                    "frac_improve": float((d < 0).mean()) if d.size else None,
                    "frac_worsen": float((d > 0).mean()) if d.size else None,
                    "step_share_exp": (sum(r.get("delta_exp", 0.0) or 0.0 for r in rs) / tot_step) if tot_step > 0 else None}
    return out

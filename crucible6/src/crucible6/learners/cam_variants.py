"""CAM architectural variants (WS-CAMV; docs/CAM_VARIANTS.md). Each is a separately named and versioned learner built
OUTSIDE the vendored sl code and the CAM-baseline adapter: neither `learners/cam/vendor/` (VENDOR.json) nor
`learners/cam_adapter.py` is edited, and CAM-baseline's numerics are untouched.

    L = CamEnsDisAdapter()                     # "CAM-ensdis-1", adapter 6.0
    L.initialize(world_config, seed)           # then exactly the v5 protocol of CamAdapter

CAM-ensdis-1: CAM-baseline plus an experimentation drive from CAM's OWN world-model ensemble (docs/CAM_VARIANTS.md 1).
At every training decision the 3 next-embedding predictors of `SLCore.wm` are evaluated for EVERY candidate action in
the decision's belief state; the disagreement (variance over members, mean over the embedding) of the chosen action
minus its mean over all candidates (the action-marginal, which removes uncertainty the agent's action does not
control) is normalised by its cumulative RMS, clipped, and added with coefficient beta to the reward that PPO's GAE and
value targets see. Every INPUT to CAM (the belief's previous reward, the memory write, the world model's reward
target) stays the declared reward, so sl's replay reproduces the collection exactly, as in CAM-baseline. Nothing else
changes: network, parameters, initialisation, PPO and its hyperparameters, adapter 6.0 segments, codecs.

With `intrinsic={"coef": 0.0}` the drive is OFF: the signal is still computed and reported, but PPO receives the
declared reward exactly as CAM-baseline does, and training is bit-identical to CAM-baseline (tests/test_cam_variants.py).
"""
from __future__ import annotations

import copy
import json
import math

import numpy as np
import torch
import torch.nn.functional as F

from .cam.codec import UnsupportedLayout
from .cam.util import pack, unpack
from .cam_adapter import ABSENT_MECHANISMS, CamAdapter, _merge

ENSDIS = "CAM-ensdis-1"
ENSDIS_VERSION = 1
# fixed before any pilot (docs/CAM_VARIANTS.md 1.3); never tuned on results
INTRINSIC_DEFAULTS = {
    "kind": "controllable_ensemble_disagreement",
    "version": ENSDIS_VERSION,
    "coef": 0.05,                    # beta: r_PPO = r_declared + beta * r_int
    "clip": 5.0,                     # r_int = clip(u / sigma, -clip, clip)
    "marginal": "uniform",           # u = d(chosen) - mean over every valid candidate action
    "normaliser": "cumulative_rms",  # sigma = sqrt(mean u^2 over every active training decision so far)
}
HYPOTHESIS = (
    "H-ENSDIS-1: an experimentation drive from CAM's own controllable world-model ensemble disagreement concentrates "
    "CAM's experimental actions on mechanism-relevant interactions with reactive matter and raises the rate at which "
    "CAM itself causes the mechanism types the declared intake signal does not reward (thermal, ignition, mixing, "
    "catalysis) above CAM-baseline's, on held-out worlds and moved start cells, without lowering intake by more than "
    "the D3 margin (docs/CAM_VARIANTS.md 2).")
PRIOR_EVIDENCE = (
    "DIAGNOSIS_PHASE2.md H1 (the declared signal rewards none of those four types); CAM_AUDIT (the ensemble's "
    "disagreement is computed but unused); Pathak et al. 2019 and Sekar et al. 2020 (ensemble disagreement as an "
    "epistemic exploration signal). No CAM evidence yet: this is the first test.")
MODIFICATION = {
    "part": "PPO reward (CAM-ensdis-1)",
    "change": "GAE rewards and value targets use r_declared + beta * clip(u / sigma, -clip, clip), with u the "
              "disagreement of CAM's own 3-member next-embedding ensemble for the chosen action minus its mean over "
              "every candidate action (one extra no-grad forward of the ensemble's MLPs per decision, counted in "
              "inference_flops); the belief's previous-reward input, the memory write and the world-model reward "
              "target stay the declared reward",
    "why": "D6-101 ruling 5: an experimentation drive from CAM's own ensemble disagreement (docs/CAM_VARIANTS.md)"}
TRAINING_MECHANISM = (
    "intrinsic experimentation drive (CAM-ensdis-1): controllable ensemble disagreement of the next-embedding "
    "predictions (chosen action minus the uniform action-marginal), cumulative-RMS normalised, clipped, beta-weighted "
    "into the PPO reward only")
VARIANTS = {ENSDIS: {"version": ENSDIS_VERSION, "base": "CAM-baseline", "hypothesis": HYPOTHESIS,
                     "prior_evidence": PRIOR_EVIDENCE, "design": "docs/CAM_VARIANTS.md"}}


def _ensdis_ppo(base):
    """A subclass of sl's PPO (vendored, unchanged) that gives GAE the combined reward and the replay the declared one.
    A segment without "r_ppo" goes through sl's methods untouched."""

    class EnsDisPPO(base):
        def update(self, seg, dev, wm_coef=None):
            steps = seg["steps"]
            if not steps or "r_ppo" not in steps[0]:
                return super().update(seg, dev, wm_coef)
            view = [dict(s, r=s["r_ppo"], r_declared=s["r"]) for s in steps]   # GAE (update) sees r_ppo
            return super().update(dict(seg, steps=view), dev, wm_coef)

        def _replay(self, seg, rows, mode, dev, m=None, start=None, final=None):
            steps = seg["steps"]
            if steps and "r_declared" in steps[0]:                              # the replay sees the declared reward
                seg = dict(seg, steps=[dict(s, r=s["r_declared"]) for s in steps])
            return super()._replay(seg, rows, mode, dev, m=m, start=start, final=final)

    EnsDisPPO.__name__ = "EnsDisPPO"
    return EnsDisPPO


class CamEnsDisAdapter(CamAdapter):
    """CAM-ensdis-1 (docs/CAM_VARIANTS.md): CamAdapter (adapter 6.0) plus the controllable-disagreement drive.

    Evaluator-side probes may set `diagnose = True` to have the signal computed in evaluation mode too (reported in
    `last_intrinsic`; never used for anything, never normalised into the learner's statistics)."""

    def __init__(self, variant: str = ENSDIS, overrides: dict | None = None, impl: str = "fast",
                 adapter_version: str = "6.0", intrinsic: dict | None = None):
        if variant not in VARIANTS:
            raise ValueError(f"unknown CAM variant {variant!r}; one of {sorted(VARIANTS)}")
        if adapter_version != "6.0":
            raise ValueError(f"{variant} is defined on CAM adapter 6.0 only (5.0 reproduces the Phase 2 pilot)")
        ov = copy.deepcopy(overrides or {})
        extra_intrinsic = ov.pop("intrinsic", None)
        super().__init__("CAM-baseline", overrides=ov, impl=impl, adapter_version=adapter_version)
        self.variant = variant
        icfg = _merge(_merge(INTRINSIC_DEFAULTS, extra_intrinsic or {}), intrinsic or {})
        if icfg["kind"] != INTRINSIC_DEFAULTS["kind"] or icfg["marginal"] != "uniform" or \
                icfg["normaliser"] != "cumulative_rms" or int(icfg["version"]) != ENSDIS_VERSION:
            raise ValueError(f"{variant} defines only {INTRINSIC_DEFAULTS['kind']} / uniform marginal / cumulative_rms")
        if not (float(icfg["coef"]) >= 0.0 and float(icfg["clip"]) > 0.0):
            raise ValueError("intrinsic coef must be >= 0 and clip > 0")
        self.cfg["intrinsic"] = icfg          # part of the header: CAM-baseline refuses these checkpoints and v.v.
        self.overrides["intrinsic"] = copy.deepcopy(icfg) if (extra_intrinsic or intrinsic) else None
        if self.overrides["intrinsic"] is None:
            del self.overrides["intrinsic"]
        self.diagnose = False
        self._force_r_ppo = False             # tests only: route coef 0 through the r_ppo path (plumbing check)
        self.last_intrinsic = None

    # ------------------------------------------------------------------ setup
    def initialize(self, config, seed: int) -> None:
        super().initialize(config, seed)
        if self.act_codec.kind != "discrete" or self.act_codec.bandwidth:
            raise UnsupportedLayout(f"{self.variant} needs a single-slot discrete action space (<= 24 ids, no "
                                    f"parallel symbols); the action-marginal over slot grammars is not defined in "
                                    f"version {ENSDIS_VERSION} (docs/CAM_VARIANTS.md 1.6)")
        sl = self.sl
        # sl's PPO, subclassed (vendored methods unchanged), rebuilt over the same model before any step: Adam is
        # constructed exactly as CamAdapter constructed it, and the replay counter is re-installed exactly as there
        self.ppo = _ensdis_ppo(sl.learner.PPO)(self.model, dict(self.cfg["learner"]))
        orig_replay = self.ppo._replay

        def counted_replay(seg, rows, *a, **k):          # accounting only (as CamAdapter.initialize)
            self._presented += len(rows) * len(seg["steps"])
            return orig_replay(seg, rows, *a, **k)

        self.ppo._replay = counted_replay
        labels = list(self.space.labels)[: sl.featurize.MAX_CAND]
        self._cand_ids = torch.as_tensor(np.stack([self._label_ids(lab) for lab in labels]))
        self._cand_phys = np.asarray([self.act_codec.to_action([lab])[0] for lab in labels], np.int64)
        self._inorm = {"sum_sq": 0.0, "count": 0}

    # ------------------------------------------------------------------ the signal
    @torch.no_grad()
    def ensemble_disagreement_all(self, st: dict) -> torch.Tensor:
        """[n, C] disagreement of the E next-embedding predictors for every candidate action c, in the belief state
        `st` (h, read after step_belief): mean over the embedding of the unbiased variance over members. The first
        layer is split (W [h; read; a] + b = W_hr [h; read] + b + W_a a), so the belief part is computed once per actor
        and the action part once per candidate."""
        m = self.model
        emb = m.labels(self._cand_ids)                                   # [C, da]
        hr = torch.cat([st["h"], st["read"]], -1)                        # [n, dh + dv]
        k0 = hr.shape[1]
        outs = []
        for net in m.wm_next:
            lin1, act, lin2 = net[0], net[1], net[2]
            zh = F.linear(hr, lin1.weight[:, :k0], lin1.bias)            # [n, H]
            za = F.linear(emb, lin1.weight[:, k0:])                       # [C, H]
            outs.append(lin2(act(zh[:, None, :] + za[None, :, :])))      # [n, C, d]
        return torch.stack(outs, 0).var(0).mean(-1)                      # [n, C]

    @torch.no_grad()
    def _decide(self, feats: list) -> dict:
        dec = super()._decide(feats)                  # CAM-baseline's decision, unchanged (same RNG draws)
        if self._eval and not self.diagnose:
            return dec
        d_all = self.ensemble_disagreement_all(self.state)
        chosen = torch.as_tensor([c[0] for c in dec["chosen"]], dtype=torch.long)
        d = d_all.gather(1, chosen[:, None]).squeeze(1)
        marg = d_all.mean(1)
        dec["ens"] = {"d": d, "marg": marg, "u": d - marg, "chosen": chosen}
        return dec

    def observe(self, transition) -> None:
        dec = self.pending
        ens = None if dec is None else dec.get("ens")
        super().observe(transition)
        if ens is None:
            self.last_intrinsic = None
            return
        n = self.n
        active = np.asarray(transition.active, bool).reshape(n)
        record = bool(self.cfg["learning"]) and not self._eval
        u = ens["u"].numpy().astype(np.float64)
        if record and active.any():                   # the normaliser moves only on active TRAINING decisions
            ua = u[active]
            self._inorm["sum_sq"] += float(np.dot(ua, ua))
            self._inorm["count"] += int(active.sum())
        sigma = self.intrinsic_sigma()
        clip = float(self.cfg["intrinsic"]["clip"])
        r_int = np.clip(u / sigma, -clip, clip) if sigma > 0 else np.zeros(n)
        r_int = np.where(active, r_int, 0.0)
        if record:
            for i in np.flatnonzero(active):
                last = self._last[i]
                if last is not None:
                    rec = last[0]
                    rec["r_int"] = float(r_int[i])
                    rec["ens_u"] = float(u[i])
                    rec["ens_d"] = float(ens["d"][i])
                    rec["ens_m"] = float(ens["marg"][i])
        self.last_intrinsic = {"u": u, "r_int": r_int, "d": ens["d"].numpy().astype(np.float64),
                               "marg": ens["marg"].numpy().astype(np.float64), "active": active,
                               "action": self._cand_phys[ens["chosen"].numpy()], "sigma": sigma,
                               "training": record}

    def intrinsic_sigma(self) -> float:
        c = self._inorm["count"]
        return math.sqrt(self._inorm["sum_sq"] / c) if c else 0.0

    # ------------------------------------------------------------------ learning
    def _segment(self, chunks: list) -> dict:
        seg = super()._segment(chunks)
        coef = float(self.cfg["intrinsic"]["coef"])
        if coef != 0.0 or self._force_r_ppo:
            for t, s in enumerate(seg["steps"]):
                rs = [c.steps[t] for c in chunks]
                s["r_ppo"] = torch.tensor([x["r"] + coef * x["r_int"] if coef else x["r"] for x in rs],
                                          dtype=torch.float32)
        self._seg_stats = self._segment_stats(chunks, coef)
        return seg

    def _segment_stats(self, chunks: list, coef: float) -> dict:
        recs = [x for c in chunks for x in c.steps]
        ri = np.asarray([x["r_int"] for x in recs], np.float64)
        u = np.asarray([x["ens_u"] for x in recs], np.float64)
        d = np.asarray([x["ens_d"] for x in recs], np.float64)
        mg = np.asarray([x["ens_m"] for x in recs], np.float64)
        a = self._cand_phys[np.asarray([x["chosen"][0] for x in recs], np.int64)]
        na = int(self.act_codec.n)
        cnt = np.bincount(a, minlength=na)
        s_ri = np.bincount(a, weights=ri, minlength=na)
        r_decl = np.asarray([x["r"] for x in recs], np.float64)
        return {"intrinsic_coef": coef, "intrinsic_sigma": self.intrinsic_sigma(),
                "intrinsic_count": int(self._inorm["count"]), "intrinsic_mean": float(ri.mean()),
                "intrinsic_abs_mean": float(np.abs(ri).mean()), "intrinsic_pos_frac": float((ri > 0).mean()),
                "intrinsic_clipped_frac": float((np.abs(ri) >= float(self.cfg["intrinsic"]["clip"])).mean()),
                "ens_u_mean": float(u.mean()), "ens_d_mean": float(d.mean()), "ens_marg_mean": float(mg.mean()),
                "declared_reward_sum": float(r_decl.sum()), "intrinsic_reward_sum": float(coef * ri.sum()),
                "intrinsic_by_action": {"count": cnt.tolist(),
                                        "mean_r_int": [float(s_ri[k] / cnt[k]) if cnt[k] else None
                                                       for k in range(na)]}}

    def update(self, budget=None):
        self._seg_stats = None
        rep = super().update(budget)
        if rep.performed and self._seg_stats is not None:
            rep.metrics.update(self._seg_stats)
            self.last_update.update(self._seg_stats)
        return rep

    # ------------------------------------------------------------------ state
    def knowledge_state(self) -> bytes:
        """CAM-baseline's knowledge state plus the drive's normaliser (a learner statistic, frozen in evaluation)."""
        return pack({"cam": super().knowledge_state(), "intrinsic_norm": json.dumps(self._inorm, sort_keys=True)})

    def _tree(self) -> dict:
        tree = super()._tree()
        tree["intrinsic_norm"] = json.dumps(self._inorm, sort_keys=True)
        return tree

    def load_checkpoint(self, checkpoint: bytes) -> None:
        super().load_checkpoint(checkpoint)           # refuses any checkpoint whose header (variant, config) differs
        t = unpack(checkpoint)
        self._inorm = json.loads(t["intrinsic_norm"])
        self.last_intrinsic = None

    # ------------------------------------------------------------------ description
    def describe_architecture(self) -> dict:
        name = self.variant
        self.variant = "CAM-baseline"                 # CamAdapter's description of the shared parts
        try:
            d = super().describe_architecture()
        finally:
            self.variant = name
        icfg = self.cfg["intrinsic"]
        d["learner"] = name
        d["variant"] = dict(VARIANTS[name], name=name, overrides={"intrinsic": icfg}, extra_overrides=self.overrides)
        d["absent_mechanisms"] = {k: v for k, v in ABSENT_MECHANISMS.items() if k != "intrinsic_reward"}
        d["training_mechanisms"] = list(d["training_mechanisms"]) + [TRAINING_MECHANISM]
        d["modifications"] = list(d["modifications"]) + [MODIFICATION]
        d["intrinsic_drive"] = {"config": dict(icfg), "normaliser_count": int(self._inorm["count"]),
                                "sigma": self.intrinsic_sigma(),
                                "reward_inputs": "declared reward only (belief, memory, world-model reward target)",
                                "candidates": int(len(self._cand_phys)),
                                "extra_compute": "one no-grad forward of the ensemble's MLPs per decision for every "
                                                 "candidate action (first layer split), counted in inference_flops"}
        return d

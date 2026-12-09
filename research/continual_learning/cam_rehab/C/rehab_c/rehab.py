"""The "rehabilitated CAM" research variant (REHAB-C deliverable 1; DIRECTIVE Part 6; Part 5 §30 Stages B, D, E).

REHAB-A's faithful CAM research copy (camrehab, imported read-only) with REHAB-B's components (rehab_b, imported
read-only) wired into every write path:

  * unified learning operator (rehab_b.operator via rehab_b.adapter_a.Governor, "governed" mode): every agent event
    is one audited transaction over ALL learned state — parameters, buffers, both AdamW optimisers, schedules, fast
    state, anchors, retention sets, CAM's promotion manager, the LCL betting-test state that sets decision authority,
    every RNG (D-REHABB-1) — plus the state added here (analytic head, evidence trackers, lineage registry and its
    promoted state, the raw-record archive). Evaluation events run under a pathway with an EMPTY write set: any write
    of learned state during evaluation raises.
  * information-gated updates (rehab_b.evidence): per-decision LCL steps and matured updates are applied only if the
    mean verified information of their targets (KL belief change of a Bayesian readout over FROZEN reference features
    of the initial network) reaches tau = 1e-3 nats (REHAB-B's gate_info). LCL value targets whose n-step window is
    not fully verified carry 0 verified information (a pending outcome is not evidence).
  * a versioned float64 analytic head (rehab_b.analytic_head.VersionedAnalyticHead) on a frozen, hash-versioned
    snapshot of everything that determines CAM's fast-layer features phi; forgetting 1.0; persisted across warm
    starts (CAM's FastBeliefState is kept, faithful, and reset at warm starts as in CAM). Columns: verified progress
    (FastBeliefState's target) and the fully verified discounted return G_t (no bootstrap). Re-versioning (new
    snapshot + exact backfill from the raw-record archive) is attempted at every granted promotion and accepted only
    if the held-out predictive log-likelihood on validation episodes does not drop.
  * a lineage promotion gate (rehab_b.lineage, noise-aware): historical bests of verified-outcome prediction and world
    prediction on every retention set across the whole warm-start lineage. It is ADDED to CAM's own per-run gate
    (which is unchanged): nothing CAM would refuse is promoted. A refusal rolls back to the last state promoted
    anywhere in the lineage (weights, schedules, fast state and the optimiser moments of that state).

Authority: the LCL selection rule and its betting tests are CAM's, unchanged. When the analytic head is enabled it
changes only the score U that the betting test evaluates: U = (2/3) (Q + P_verified + G_hat), which keeps U's range
[0, 2] (so the maximal tilt at a given alpha is unchanged); alpha still comes only from the ordinary betting test.
"""
from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from camlive_c8db8c48a.predict.lcl import nstep_parts
from camrehab.learner import CamLearner, LCLProvider, WorldProvider, lcl_rows
from camrehab.model import FAST_KIND
from camrehab.store import make_inputs
from rehab_b.adapter_a import Governor
from rehab_b.analytic_head import IncompatibleFeatureVersion, VersionedAnalyticHead, _source_digest
from rehab_b.evidence import EvidenceTracker, bernoulli_information
from rehab_b.lineage import Capability, LineageGate, LineageRegistry
from rehab_b.operator import obj_digest, tensor_digest


# ================================================================================================ helpers
class Frozen:
    """Holder of an immutable object inside governed state: deep copies share it, digests use its content hash."""
    __slots__ = ("obj", "tag")

    def __init__(self, obj: Any, tag: Optional[str] = None):
        self.obj = obj
        self.tag = tag or obj_digest(obj)

    def __deepcopy__(self, memo):
        return self

    def __repr__(self) -> str:
        return f"Frozen({self.tag})"


class GrowList:
    """Append-only list of immutable items inside governed state (snapshot = shallow copy, digest = item ids)."""
    __slots__ = ("items", "ids")

    def __init__(self, items=None, ids=None):
        self.items = list(items or [])
        self.ids = list(ids or [])

    def append(self, item: Any, key: str) -> None:
        self.items.append(item)
        self.ids.append(key)

    def __deepcopy__(self, memo):
        return GrowList(self.items, self.ids)

    def __len__(self) -> int:
        return len(self.items)

    def __repr__(self) -> str:
        return f"GrowList({len(self.ids)}:{hashlib.sha256('|'.join(self.ids).encode()).hexdigest()[:16]})"


@dataclass
class RehabConfig:
    info_gate: bool = True            # Stage D: evidence-gated updates (REHAB-B gate_info)
    tau: float = 1e-3
    analytic: bool = True             # Stage B: the versioned analytic head is maintained
    use_analytic: bool = True         # ... and its value estimate enters U ("new learner enabled")
    reversion: bool = True
    lineage_gate: bool = True         # Stage E: lineage gate added to CAM's gate
    tol_ver: float = 0.05             # nats per record (verified-outcome log loss)
    tol_world: float = 0.25           # nats per record (world-model NLL)
    lineage_alpha: float = 0.05
    archive_max: int = 8000
    governed: bool = True             # Stage D: unified operator over every write path
    no_context_prior: bool = False    # Stage F arm "episodic retrieval disabled": p_base = uniform

    def to_dict(self) -> dict:
        return asdict(self)


# ================================================================================================ feature snapshot
class FeatureSnapshotC(torch.nn.Module):
    """Frozen copy of every module of REHAB-A's CamResearchModel that determines phi (frozen proxies, tokenizer, core,
    action / goal encoders, outcome query, trunk, candidate attention, feature map). Version = sha256 of their
    parameter and buffer bytes in name order + the source files of the module classes + dtype."""

    def __init__(self, model: Any, label: str = ""):
        super().__init__()
        m = copy.deepcopy(model)
        m.heads = torch.nn.ModuleDict()            # heads do not determine phi
        m._init_state = {}
        for p in m.parameters():
            p.requires_grad_(False)
        m.eval()
        self.m = m
        self.label = label
        self.version = self.compute_version()

    def compute_version(self) -> str:
        h = hashlib.sha256()
        for n, p in sorted(self.m.named_parameters()):
            h.update(f"p|{n}|{tensor_digest(p)}\n".encode())
        for n, b in sorted(self.m.named_buffers()):
            h.update(f"b|{n}|{tensor_digest(b)}\n".encode())
        for s in _source_digest(self.m):
            h.update(f"src|{s}\n".encode())
        h.update(f"dtype|{torch.get_default_dtype()}|mode|eval\n".encode())
        return h.hexdigest()[:24]

    def check(self) -> None:
        v = self.compute_version()
        if v != self.version:
            raise IncompatibleFeatureVersion(f"feature snapshot {self.version} was modified (now {v})")

    @torch.no_grad()
    def phi(self, recs_or_views: Sequence[Any], only_chosen: bool = False) -> np.ndarray:
        """[B, N, F] float64 features of the snapshot (N = 1 with only_chosen)."""
        out = []
        m = self.m
        for i in range(0, len(recs_or_views), 64):
            x = make_inputs(recs_or_views[i:i + 64], only_chosen=only_chosen)
            c = m.encode_context(x)
            z = m.latent(c.b, c.h, x.pad, m.encode_actions(x.cands), m.encode_goal(x.goal))
            out.append(m.features(z)[:, :, 0].double().numpy())
        return np.concatenate(out, 0) if out else np.zeros((0, 1, self.m.cfg.n_features))


class AnalyticHeadC:
    """Two VersionedAnalyticHead columns (verified progress; verified discounted return G) on one frozen snapshot."""
    COLS = ("progress", "G")

    def __init__(self, model: Any, label: str = "v0"):
        self.snap = FeatureSnapshotC(model, label)
        pr = model.fast_prior.prior(FAST_KIND)
        self.priors = {"progress": {k: pr[k].detach() for k in ("mu", "V", "a", "b")},
                       "G": {"mu": torch.zeros_like(pr["mu"]).detach(), "V": pr["V"].detach(), "a": pr["a"].detach(),
                             "b": pr["b"].detach()}}
        self.heads = {c: VersionedAnalyticHead(self.snap, self.priors[c]) for c in self.COLS}
        self.versions: List[dict] = [{"label": label, "version": self.snap.version, "n": 0}]
        self.archived: List[dict] = []

    @property
    def version(self) -> str:
        return self.snap.version

    def update(self, phi: np.ndarray, y: Dict[str, np.ndarray]) -> None:
        for c in self.COLS:
            self.heads[c].update(phi, y[c], self.heads[c].current)
        self.versions[-1]["n"] = self.heads["G"].blocks[self.heads["G"].current]["n"]

    def predict(self, phi: np.ndarray, col: str):
        return self.heads[col].predict_phi(phi)

    def loglik(self, phi: np.ndarray, y: Dict[str, np.ndarray]) -> np.ndarray:
        """Per-row Student-t log predictive density summed over the columns (held-out scoring of versions)."""
        from scipy.stats import t as st
        tot = np.zeros(len(phi))
        for c in self.COLS:
            p = self.heads[c].post
            mean = phi @ p["mu"]
            q = np.einsum("bf,fg,bg->b", phi, p["V"], phi)
            scale2 = p["b"] / p["a"] * (1.0 + q)
            tot += st.logpdf(np.asarray(y[c], np.float64), df=2 * p["a"], loc=mean, scale=np.sqrt(scale2))
        return tot

    def state_summary(self) -> dict:
        return {"version": self.version, "versions": self.versions, "n": self.versions[-1]["n"],
                "archived": len(self.archived)}

    def digest_view(self) -> dict:
        return {"version": self.version, "post": {c: self.heads[c].post for c in self.COLS},
                "stats": {c: self.heads[c].blocks[self.heads[c].current] for c in self.COLS},
                "versions": self.versions, "archived": [a["version"] for a in self.archived]}


class GaussTracker:
    """Precision of a reference Bayesian linear readout for Gaussian targets (CAM's gaussian_update KL)."""

    def __init__(self, n_features: int, prior_var: float = 1.0):
        self.F = n_features
        self.Lam = np.eye(n_features) / prior_var
        self.absorbed: set = set()

    def s(self, phi: np.ndarray) -> np.ndarray:
        S = np.linalg.inv(self.Lam)
        return np.einsum("bf,fg,bg->b", phi, 0.5 * (S + S.T), phi)

    def absorb(self, keys, phi, r) -> None:
        for k, f, rr in zip(keys, phi, r):
            if k in self.absorbed:
                continue
            self.absorbed.add(k)
            self.Lam += np.outer(f, f) / max(float(rr), 1e-6)

    def state_dict(self):
        return {"Lam": self.Lam.copy(), "absorbed": sorted(self.absorbed)}


def gauss_information(e2: np.ndarray, r: np.ndarray, s: np.ndarray) -> np.ndarray:
    """KL belief change of a Gaussian readout (noise variance r, prior predictive variance s) after a residual e."""
    q = s / np.maximum(r, 1e-9)
    return 0.5 * (np.log1p(q) - q / (1 + q)) + 0.5 * e2 * s / (r + s) ** 2


# ================================================================================================ LCL provider
class LCLProviderC(LCLProvider):
    """CAM's LCL provider (same rows, targets, loss) that also records the components of its targets for the
    evidence gate: verified part (pending -> 0, as CAM), bootstrap part, whether the window is fully verified."""

    def loss(self, L, batch):
        rows = lcl_rows(L.store, self.c, self.rng, train=True)
        if not rows:
            return None, {}
        c = self.c
        parts, boot_rec, wver = [], [], []
        for recs, t in rows:
            rew = [float(r.verified["r_obj"]) if r.verified is not None else 0.0 for r in recs]
            part, bi = nstep_parts(rew, t, c.n_step, c.gamma, None, c.bootstrap)
            end = bi if bi is not None else min(len(recs), t + c.n_step)
            wver.append(all(recs[k].verified is not None for k in range(t, end)))
            parts.append((part, (bi - t) if bi is not None else 0))
            boot_rec.append(recs[bi] if bi is not None else None)
        y = torch.tensor([p for p, _ in parts], dtype=torch.float32)
        yv = y.clone()
        boot = torch.zeros_like(y)
        bi_rows = [i for i, b in enumerate(boot_rec) if b is not None]
        if bi_rows:
            with torch.no_grad():
                X = make_inputs([boot_rec[i] for i in bi_rows])
                bo = L.model.decide_forward(X, with_phi=False)
                bq = torch.sigmoid(bo.q_logit).mean(-1).masked_fill(~X.cand_mask, -1.0).max(-1).values.clamp_min(0.0)
                for r_, i in enumerate(bi_rows):
                    boot[i] = c.gamma ** parts[i][1] * bq[r_]
                    y[i] = y[i] + boot[i]
        y = y.clamp(0.0, 1.0)
        vy = torch.tensor([1.0 if (recs[t].verified is not None and recs[t].verified["new"] > 0) else 0.0
                           for recs, t in rows])
        vm = torch.tensor([recs[t].verified is not None for recs, t in rows])
        recs1 = [recs[t] for recs, t in rows]
        out = L.model.decide_forward(make_inputs(recs1, only_chosen=True), with_phi=False)
        q = out.q_logit[:, 0]
        l_val = F.binary_cross_entropy_with_logits(q, y.unsqueeze(-1).expand_as(q))
        loss = c.w_value * l_val
        m = {"value": float(l_val.detach()), "y_mean": float(y.mean()), "rows": float(len(rows))}
        if c.w_verified > 0 and bool(vm.any()):
            vl = out.ver_logit[:, 0]
            loss = loss + c.w_verified * F.binary_cross_entropy_with_logits(vl[vm], vy[vm])
            m["verified_pos"] = float(vy[vm].mean())
        else:
            m["verified_pos"] = 0.0
        L._ev["lcl"] = {"recs": recs1, "y": y.double().numpy(), "y_ver": yv.double().numpy(),
                        "boot": boot.double().numpy(), "wver": np.array(wver),
                        "p": torch.sigmoid(q.detach()).mean(-1).double().numpy(),
                        "vy": vy.double().numpy(), "vm": vm.numpy(),
                        "pv": torch.sigmoid(out.ver_logit.detach()[:, 0]).double().numpy()}
        return loss, m


# ================================================================================================ learner
class RehabLearner(CamLearner):
    def __init__(self, model, store, cfg, rc: RehabConfig):
        super().__init__(model, store, cfg)
        self.rc = rc
        if "lcl" in self.providers:
            self.providers["lcl"] = LCLProviderC(cfg, cfg.seed)
        Fd = model.cfg.n_features
        self.ref = Frozen(FeatureSnapshotC(model, "reference"), "ref")
        self.trackers = {"lcl": EvidenceTracker(Fd), "ver": EvidenceTracker(Fd), "world": GaussTracker(Fd)}
        self._ev: Dict[str, Any] = {}
        self.gate_log: List[dict] = []
        self.counters.update(skipped_info=0, lineage_refused=0, reversions=0, reversions_refused=0)
        self.lineage = LineageRegistry(None)
        self.lgate = LineageGate(self.lineage, "noise_aware", rc.lineage_alpha)
        self.lineage_state: Optional[Frozen] = None
        self.n_promo_attempts = 0
        self.after_promotion = None            # set by the agent (analytic re-versioning)

    # ---------------------------------------------------------------------------------------------- evidence
    @torch.no_grad()
    def _evidence(self, batch) -> Dict[str, Any]:
        ref = self.ref.obj
        infos, absorb = [], []
        ev = self._ev.get("lcl")
        if ev is not None:
            phi = ref.phi(ev["recs"], only_chosen=True)[:, 0]
            keys = [r.exp_id for r in ev["recs"]]
            s = self.trackers["lcl"].s(phi)
            pv = np.clip(ev["p"] - ev["boot"], 1e-6, 1 - 1e-6)
            iv = bernoulli_information(pv, np.clip(ev["y_ver"], 0, 1), s) * ev["wver"]
            infos.append(iv)
            sel = np.where(ev["wver"])[0]
            if len(sel):
                absorb.append(("lcl", [keys[i] for i in sel], phi[sel], pv[sel]))
            if ev["vm"].any():
                sv = self.trackers["ver"].s(phi)
                m = ev["vm"]
                infos.append(bernoulli_information(np.clip(ev["pv"][m], 1e-6, 1 - 1e-6), ev["vy"][m], sv[m]))
                absorb.append(("ver", [keys[i] for i in np.where(m)[0]], phi[m], ev["pv"][m]))
        if batch:
            recs = [r for r in batch if r.obs_next is not None and r.verified is not None]
            if recs:
                was = self.model.training
                self.model.eval()
                o = self.model.decide_forward(make_inputs(recs, only_chosen=True), with_phi=False)
                mean, lv = self.model.world_pred(o.z[:, 0])
                self.model.train(was)
                tgt = np.stack([r.obs_next - r.obs_before for r in recs]).astype(np.float64)
                e2 = ((tgt - mean.double().numpy()) ** 2).mean(-1)
                rv = lv.exp().double().numpy().mean(-1)
                phi = ref.phi(recs, only_chosen=True)[:, 0]
                s = self.trackers["world"].s(phi)
                infos.append(gauss_information(e2, rv, s))
                absorb.append(("world", [r.exp_id for r in recs], phi, rv))
        info = np.concatenate(infos) if infos else np.zeros(0)
        return {"info": info, "absorb": absorb}

    def _absorb(self, absorb) -> None:
        for kind, keys, phi, p in absorb:
            self.trackers[kind].absorb(keys, phi, p)

    def frequent_update(self, names, trigger, fresh_ids=()):
        if not self.cfg.learn:
            return {"applied": False, "skip": "learning disabled"}
        batch = None
        if any(self.providers[n].uses_batch for n in names if n in self.providers):
            batch = self._sample(fresh_ids)
        self._ev = {}
        losses, metrics, grads, groups = self.collect(names, batch)
        ev = self._evidence(batch) if self.rc.info_gate else {"info": np.zeros(0), "absorb": []}
        info = ev["info"]
        info_mean = float(info.mean()) if info.size else 0.0
        g = {"i": len(self.update_log), "trigger": trigger, "n_targets": int(info.size), "info_mean": info_mean,
             "info_max": float(info.max()) if info.size else 0.0, "run": self.run_id}
        if self.rc.info_gate and grads and info_mean < self.rc.tau:
            row = {"i": len(self.update_log), "trigger": trigger, "run": self.run_id, "providers": sorted(grads),
                   "losses": losses, "metrics": metrics, "applied": False,
                   "skip": f"information gate: {info_mean:.3g} < tau {self.rc.tau:g}", "info_mean": info_mean}
            self.counters["skipped_info"] += 1
            self.update_log.append(row)
            g["applied"] = False
            self.gate_log.append(g)
            return row
        row = self.apply_step(grads, groups, trigger, losses, metrics)
        row["info_mean"] = info_mean
        if row.get("applied"):
            self._absorb(ev["absorb"])
        g["applied"] = bool(row.get("applied"))
        self.gate_log.append(g)
        return row

    def run_providers(self, names, steps, trigger="lcl per-decision"):
        out = []
        for _ in range(max(1, int(steps))):
            r = self.frequent_update([n for n in names if n in self.providers], trigger)
            out.append(r)
            if not r.get("applied"):
                if str(r.get("skip", "")).startswith("information gate"):
                    continue
                break
            self.counters["lcl_per_decision"] += 1
        return out

    def learn(self, plan):
        names = list(self.providers)
        out = []
        for _ in range(plan["steps"]):
            r = self.frequent_update(names, f"matured_outcomes:{plan['units']}", plan["exp_ids"])
            out.append(r)
            if not r.get("applied"):
                if str(r.get("skip", "")).startswith("information gate"):
                    continue
                break
            self.counters["matured"] += 1
            self.frequent_since_promotion += 1
        self.store.pop_queue()
        return out

    # ---------------------------------------------------------------------------------------------- lineage gate
    @torch.no_grad()
    def capability_metrics(self) -> Dict[str, dict]:
        """Learner-side verified capabilities on every retention set (records with verified labels only)."""
        out = {}
        was = self.model.training
        self.model.eval()
        try:
            for key, s in self.retention_sets.items():
                recs = [r for r in s["records"] if r.verified is not None and r.obs_next is not None]
                if len(recs) < 4:
                    continue
                o = self.model.decide_forward(make_inputs(recs, only_chosen=True), with_phi=False)
                y = torch.tensor([1.0 if r.verified["new"] > 0 else 0.0 for r in recs], dtype=torch.float64)
                lg = o.ver_logit[:, 0].double()
                nll = F.binary_cross_entropy_with_logits(lg, y, reduction="none").numpy()
                mean, lv = self.model.world_pred(o.z[:, 0])
                tgt = torch.from_numpy(np.stack([r.obs_next - r.obs_before for r in recs]).astype(np.float32))
                wn = (0.5 * ((tgt - mean) ** 2 * torch.exp(-lv) + lv + math.log(2 * math.pi))).mean(-1).double().numpy()
                out[f"ver/{key}"] = {"value": float(-nll.mean()), "vec": (-nll).tolist()}
                out[f"world/{key}"] = {"value": float(-wn.mean()), "vec": (-wn).tolist()}
        finally:
            self.model.train(was)
        return out

    def snapshot_full(self) -> Frozen:
        st = {"model": copy.deepcopy(self.model.state_dict()), "sched_step": dict(self.sched_step),
              "fast": self.fast_state.clone(), "opt": {k: copy.deepcopy(o.state_dict()) for k, o in self.optimizers.items()}}
        return Frozen(st, f"promoted:{self.run_id}:{self.n_promo_attempts}:{self.counters['frequent']}")

    def rollback(self, state) -> None:
        """Rollback to a promoted state: weights, schedules, fast state AND the optimiser moments of that state
        (CAM clears the moments instead)."""
        st = state.obj if isinstance(state, Frozen) else state
        with torch.no_grad():
            self.model.load_state_dict(st["model"])
        self.sched_step = dict(st["sched_step"])
        self.fast_state = st["fast"].clone()
        for k, o in self.optimizers.items():
            if "opt" in st and k in st["opt"]:
                o.load_state_dict(copy.deepcopy(st["opt"][k]))
            else:
                o.state.clear()
        self.counters["rollbacks"] += 1
        self.invalidate_probe()
        self.update_log.append({"i": len(self.update_log), "trigger": "rollback", "run": self.run_id,
                                "applied": False, "rollback": True})

    def promote(self, reason: str, family: Optional[str] = None) -> dict:
        if family is not None:
            self.freeze_retention_set(family)
        self.frequent_since_promotion = 0
        self.n_promo_attempts += 1
        val = self.validate()
        ret = self.retention_metrics()
        prev = (self.ckpt.promoted_state, self.ckpt.promoted_metrics)
        state = self.snapshot_full()
        row = self.ckpt.promote(state, val, ret, held_out_evidence=bool(val))      # CAM's own gate, unchanged
        row["cam_promoted"] = bool(row["promoted"])
        if self.rc.lineage_gate:
            caps = self.capability_metrics()
            for k in caps:
                if k not in self.lineage.caps:
                    kind, setkey = k.split("/", 1)
                    self.lineage.register(Capability(k, "head", setkey.split("@")[0], kind, True, "continuous",
                                                     len(caps[k]["vec"]),
                                                     self.rc.tol_ver if kind == "ver" else self.rc.tol_world))
            dec = self.lgate.decide(caps)
            row["lineage_promoted"], row["lineage_reasons"] = dec.promoted, dec.reasons
            row["lineage_drops"] = dec.drops
            row["lineage_baselines"] = sum(1 for k in caps if k in self.lineage.best)
            if row["promoted"] and not dec.promoted:
                self.ckpt.promoted_state, self.ckpt.promoted_metrics = prev
                row["promoted"] = False
                row["reasons"] = list(row["reasons"]) + ["lineage gate: " + "; ".join(dec.reasons)[:400]]
                self.counters["lineage_refused"] += 1
            self.lineage.record(self.run_id, f"#{self.n_promo_attempts}", caps, bool(row["promoted"]))
        row.update(reason=reason, run=self.run_id, frequent=self.counters["frequent"], n_updates=len(self.update_log))
        if row["promoted"]:
            self.counters["promotions"] += 1
            self.lineage_state = state
            if self.after_promotion is not None:
                row["reversion"] = self.after_promotion()
        else:
            self.counters["promotions_refused"] += 1
            target = self.lineage_state if self.rc.lineage_gate else self.ckpt.promoted_state
            if target is not None:
                self.rollback(target)
                row["rolled_back"] = True
        self.promotion_log.append(row)
        return row


# ================================================================================================ governor
class GovernorC(Governor):
    """REHAB-B's Governor ("governed": one transaction per agent event over all learned state) extended with the
    state REHAB-C adds, and an evaluation pathway with an empty write set."""

    EVAL = "agent.evaluation_event"

    def __init__(self, agent: Any, extra: Dict[str, tuple]):
        super().__init__(agent, "governed")
        for name, (get, set_, dig) in extra.items():
            self.op.registry.add_aux(name, get, set_, digest=dig)
        # REHAB-VERIFY B1: the two bypasses REHAB-B's registry did not cover — the process-global Python / numpy RNGs
        # and module train/eval mode flags — are sealed state here
        self.op.registry.add_rng("python_global", "python")
        self.op.registry.add_rng("numpy_global", "numpy")
        self.op.registry.add_aux("mode_flags", self._flags, self._set_flags)
        self.op.declare(self.EVAL, (), description="evaluation (learning off): must not write learned state")
        self.op.seal()

    def _modules(self):
        ag = self.agent
        mods = {"model": ag.model, "ref_snapshot": ag.learner.ref.obj}
        if getattr(ag, "analytic", None) is not None:
            mods["analytic_snapshot"] = ag.analytic.snap
        return mods

    def _flags(self) -> Dict[str, bool]:
        return {f"{k}.{n}": bool(m.training) for k, mod in self._modules().items() for n, m in mod.named_modules()}

    def _set_flags(self, v: Dict[str, bool]) -> None:
        for k, mod in self._modules().items():
            for n, m in mod.named_modules():
                key = f"{k}.{n}"
                if key in v:
                    m.training = bool(v[key])

    def _event(self, ev: str, fn):
        """Learning events: one transaction each (write set = all learned state, audited, rollback on error).
        Evaluation (learning off): a guarded block with an empty write set, checked at its boundaries — the seal is
        verified when evaluation starts and when it ends, so any write of learned state during evaluation raises
        BypassError (same guarantee as one empty-write-set transaction per event, at block granularity)."""
        def wrapper(*a, **kw):
            if ev == "set_mode":
                entering_eval = not bool((a[0] if a else kw.get("m", {})).get("learning", True))
                if self.agent.learning and entering_eval:
                    self.op.verify_sealed("before evaluation")
                    self.op.stats["evaluation_blocks"] += 1
                elif (not self.agent.learning) and not entering_eval:
                    self.op.verify_sealed("after evaluation (empty write set)")
                tx = self.op.apply(f"agent.{ev}", fn, *a, **kw)
                return tx.result
            if not self.agent.learning:
                self.op.stats["evaluation_events"] += 1
                return fn(*a, **kw)
            tx = self.op.apply(f"agent.{ev}", fn, *a, **kw)
            return tx.result
        return wrapper

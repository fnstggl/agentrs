"""Lineage retention baselines (DIRECTIVE Part 6 item 4; Part 5 §30 Stage E).

CAM Live's gate (credit/checkpoint.py:919-999, agent.py:1355-1366 at c8db8c48a) compares a candidate with the LAST
PROMOTED checkpoint of the CURRENT run's CheckpointManager (root ``<run>/promoted``); the first promotion attempt of
every warm-started run therefore has no baseline and its retention metrics are not compared with anything
(audit §4 finding 4). ``CamRunGate`` replicates that logic exactly (max_retention_drop 0.1 and max_validation_drop
0.5 as in AgentSettings).

``LineageRegistry`` is a persistent, append-only, hash-chained record of every evaluated checkpoint of the whole
warm-start lineage and of the HISTORICAL BEST of every registered capability (heads, encoders, routing), stored
outside any run directory so that a warm start inherits it. ``LineageGate`` compares a candidate with those bests:
  * fixed rule:    block if best - value > tol (same tolerance as CAM: isolates the effect of the baseline choice);
  * noise-aware:   block only if the drop exceeds tol AND is statistically supported: with per-record vectors for
                   the best and the candidate (same frozen evaluation set), an exact one-sided McNemar (sign) test on
                   discordant records (proportions) or a one-sided paired-t lower confidence bound > 0 (continuous);
                   for aggregate proportions only (the audit replay), the one-sided 95% Wilson upper bound of the
                   candidate below best - tol (a drop that sampling noise of n records cannot explain).
Capabilities can be retired only by an explicit, logged revision (knowledge revision is not forgetting, Part 5
§11F); a missing measurement of a registered capability blocks (fail closed).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


def wilson(p: float, n: int, z: float = 1.6448536269514722) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar_one_sided(best_vec: Sequence[int], cand_vec: Sequence[int]) -> float:
    """P(at least b discordant records favour the best | discordant records equally likely either way)."""
    b = sum(1 for x, y in zip(best_vec, cand_vec) if x and not y)       # best right, candidate wrong
    c = sum(1 for x, y in zip(best_vec, cand_vec) if y and not x)
    n = b + c
    if n == 0:
        return 1.0
    return sum(math.comb(n, k) for k in range(b, n + 1)) / 2 ** n


def paired_drop_lcb(best_vec: Sequence[float], cand_vec: Sequence[float], higher_is_better: bool = True,
                    alpha: float = 0.05) -> float:
    """One-sided (1 - alpha) lower confidence bound of the mean per-record drop (paired t)."""
    from scipy import stats
    b = [float(x) for x in best_vec]
    c = [float(x) for x in cand_vec]
    d = [(x - y) if higher_is_better else (y - x) for x, y in zip(b, c)]
    n = len(d)
    if n < 2:
        return float("-inf")
    m = sum(d) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1))
    return m - stats.t.ppf(1 - alpha, n - 1) * sd / math.sqrt(n)


@dataclass
class Capability:
    cap_id: str
    component: str              # "head" | "encoder" | "routing" | "policy"
    family: str
    metric: str
    higher_is_better: bool = True
    kind: str = "proportion"    # "proportion" (n records) | "continuous"
    n: int = 0
    tol: float = 0.1            # absolute tolerance (in metric units)
    eval_set_sha: str = ""      # fingerprint of the frozen (evaluator-held) set the metric is measured on
    active: bool = True


class LineageRegistry:
    def __init__(self, path: Optional[str] = None):
        self.path = path
        self.caps: Dict[str, Capability] = {}
        self.best: Dict[str, Dict[str, Any]] = {}
        self.events: List[Dict[str, Any]] = []
        self.head = "0" * 64
        if path and os.path.exists(path):
            self.load()

    # ---- persistence (atomic, hash-chained) ---------------------------------------------------------------------
    def _event(self, e: Dict[str, Any]) -> None:
        e = dict(e, ts=e.get("ts", time.time()), prev=self.head)
        e["hash"] = hashlib.sha256(json.dumps(e, sort_keys=True, default=str).encode()).hexdigest()
        self.head = e["hash"]
        self.events.append(e)

    def save(self) -> None:
        if not self.path:
            return
        body = {"caps": {k: asdict(c) for k, c in self.caps.items()}, "best": self.best, "events": self.events,
                "head": self.head}
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(body, f, sort_keys=True, default=str)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)

    def load(self) -> None:
        with open(self.path) as f:
            body = json.load(f)
        prev = "0" * 64
        for e in body["events"]:
            e2 = {k: v for k, v in e.items() if k != "hash"}
            if e2.get("prev") != prev or hashlib.sha256(json.dumps(e2, sort_keys=True, default=str).encode()).hexdigest() != e["hash"]:
                raise RuntimeError("lineage registry event chain is broken (edited or truncated)")
            prev = e["hash"]
        if prev != body["head"]:
            raise RuntimeError("lineage registry head does not match its events")
        self.caps = {k: Capability(**c) for k, c in body["caps"].items()}
        self.best, self.events, self.head = body["best"], body["events"], body["head"]

    # ---- capabilities -----------------------------------------------------------------------------------------------
    def register(self, cap: Capability) -> None:
        if cap.cap_id in self.caps:
            return
        self.caps[cap.cap_id] = cap
        self._event({"event": "register", "cap": asdict(cap)})

    def retire(self, cap_id: str, reason: str) -> None:
        """Explicit revision: the capability is no longer wanted / its ground truth legitimately changed."""
        self.caps[cap_id].active = False
        self._event({"event": "retire", "cap_id": cap_id, "reason": reason})

    def record(self, run: str, ckpt: str, metrics: Dict[str, Any], promoted: bool) -> None:
        """Log an evaluated checkpoint; bests are updated from PROMOTED checkpoints only (a refused checkpoint never
        becomes a reference)."""
        self._event({"event": "evaluated", "run": run, "ckpt": ckpt, "metrics": metrics, "promoted": promoted})
        if not promoted:
            return
        for k, v in metrics.items():
            if k not in self.caps:
                continue
            val = v["value"] if isinstance(v, dict) else v
            cap = self.caps[k]
            old = self.best.get(k)
            better = old is None or (val > old["value"] if cap.higher_is_better else val < old["value"])
            if better:
                self.best[k] = {"value": val, "run": run, "ckpt": ckpt,
                                "vec": v.get("vec") if isinstance(v, dict) else None}
                self._event({"event": "new_best", "cap_id": k, "value": val, "run": run, "ckpt": ckpt})


@dataclass
class GateDecision:
    promoted: bool
    reasons: List[str] = field(default_factory=list)
    drops: Dict[str, float] = field(default_factory=dict)


class LineageGate:
    def __init__(self, registry: LineageRegistry, mode: str = "noise_aware", alpha: float = 0.05):
        assert mode in ("fixed", "noise_aware")
        self.reg, self.mode, self.alpha = registry, mode, alpha

    def decide(self, metrics: Dict[str, Any], validation_ok: bool = True, validation_reasons: Sequence[str] = ()
               ) -> GateDecision:
        dec = GateDecision(True)
        if not validation_ok:
            dec.reasons += list(validation_reasons) or ["validation"]
        for k, cap in self.reg.caps.items():
            if not cap.active:
                continue
            best = self.reg.best.get(k)
            if best is None:
                continue
            if k not in metrics:
                dec.reasons.append(f"{k}: registered capability not measured (fail closed)")
                continue
            v = metrics[k]
            val = v["value"] if isinstance(v, dict) else v
            drop = (best["value"] - val) if cap.higher_is_better else (val - best["value"])
            dec.drops[k] = drop
            if drop <= cap.tol:
                continue
            if self.mode == "fixed":
                dec.reasons.append(f"{k}: {val:.4g} vs lineage best {best['value']:.4g} ({best['run']}/{best['ckpt']}): "
                                   f"drop {drop:.4g} > {cap.tol:g}")
                continue
            vec = v.get("vec") if isinstance(v, dict) else None
            if vec is not None and best.get("vec") is not None and cap.kind == "proportion":
                pval = mcnemar_one_sided(best["vec"], vec)
                if pval < self.alpha:
                    dec.reasons.append(f"{k}: paired drop {drop:.4g} vs lineage best ({best['run']}/{best['ckpt']}), "
                                       f"McNemar p={pval:.3g}")
            elif vec is not None and best.get("vec") is not None:
                lcb = paired_drop_lcb(best["vec"], vec, cap.higher_is_better, self.alpha)
                if lcb > 0:
                    dec.reasons.append(f"{k}: paired mean drop {drop:.4g} > {cap.tol:g} vs lineage best "
                                       f"({best['run']}/{best['ckpt']}), one-sided {1 - self.alpha:.0%} LCB {lcb:.3g} > 0")
            elif cap.kind == "proportion" and cap.n > 0:
                lo, hi = wilson(val if cap.higher_is_better else 1 - val, cap.n)
                ref = best["value"] if cap.higher_is_better else 1 - best["value"]
                if hi < ref - cap.tol:
                    dec.reasons.append(f"{k}: {val:.4g} (95% upper {hi:.3g}) vs lineage best {best['value']:.4g} "
                                       f"({best['run']}/{best['ckpt']}): beyond n={cap.n} sampling noise")
            else:
                dec.reasons.append(f"{k}: drop {drop:.4g} > {cap.tol:g} vs lineage best")
        dec.promoted = not dec.reasons
        return dec


class CamRunGate:
    """Faithful replica of CheckpointManager.promote's retention/validation comparison with a per-run manager: the
    baseline is the last promoted checkpoint of THIS run (None for the first attempt after a warm start)."""

    def __init__(self, max_retention_drop: float = 0.1, max_validation_drop: float = 0.5):
        self.max_retention_drop, self.max_validation_drop = max_retention_drop, max_validation_drop
        self.run: Optional[str] = None
        self.base: Optional[Dict[str, Any]] = None

    def new_run(self, run: str) -> None:
        self.run, self.base = run, None              # a fresh <run>/promoted CheckpointManager

    def decide(self, retention: Dict[str, float], validation: Dict[str, float],
               extra_reasons: Sequence[str] = ()) -> GateDecision:
        dec = GateDecision(True, list(extra_reasons))
        if not retention:
            dec.reasons.append("no retention metric supplied")
        if self.base is not None and not dec.reasons:
            for k, old in self.base["retention"].items():
                if k not in retention:
                    dec.reasons.append(f"retention metric {k} not measured")
                    continue
                dec.drops[k] = old - retention[k]
                if retention[k] < old - self.max_retention_drop:
                    dec.reasons.append(f"retention {k} dropped {old - retention[k]:.6g} (> {self.max_retention_drop}): forgetting")
            for k, old in self.base["validation"].items():
                if k in validation and validation[k] < old - self.max_validation_drop:
                    dec.reasons.append(f"validation {k} dropped {old - validation[k]:.6g}")
        dec.promoted = not dec.reasons
        if dec.promoted:
            self.base = {"retention": dict(retention), "validation": dict(validation)}
        return dec


# =====================================================================================================================
# The live promotion attempts published by AUDIT-1 (audit/CAM_LIVE_AUDIT.md §9; 24-record retention sets, decision
# agreement with the reference policy recorded when each set was frozen). Validation outcomes are taken from the
# table's "promoted" column; NWL magnitudes for the refused rows are given there only as ranges.
# =====================================================================================================================
AUDIT_FAMILIES = ("cm-live", "cm-planning", "mech", "record-item", "webfact")
AUDIT_ATTEMPTS: List[Dict[str, Any]] = [
    {"run": "20261201T013144Z", "ckpt": "#1", "agr": (1.0, 1.0, 1.0, 1.0, 1.0), "validation_refused": None},
    {"run": "20261201T062427Z", "ckpt": "#1", "agr": (1.0, 1.0, 1.0, 1.0, 1.0), "validation_refused": None},
    {"run": "20261201T062427Z", "ckpt": "#2", "agr": (1.0, 1.0, 1.0, 1.0, 1.0),
     "validation_refused": "neg_world_loss drops 0.36-1.11 (audit §9)"},
    {"run": "20261201T062427Z", "ckpt": "#4", "agr": (0.458, 0.583, 1.0, 1.0, 1.0),
     "validation_refused": "NWL -4.0 (audit §9)"},
    {"run": "20261201T231705Z", "ckpt": "#1", "agr": (1.0, 1.0, 1.0, 1.0, 1.0), "validation_refused": None},
    {"run": "20261202T204943Z", "ckpt": "#1", "agr": (1.0, 1.0, 1.0, 1.0, 1.0), "validation_refused": None},
    {"run": "run20", "ckpt": "#1", "agr": (0.958, 0.125, 1.0, 1.0, 0.875), "validation_refused": None},
    {"run": "run22", "ckpt": "#1", "agr": (0.833, 1.0, 0.25, 0.125, 0.0), "validation_refused": None},
    {"run": "run22", "ckpt": "#2", "agr": (0.542, 0.917, 0.0, 0.75, 1.0), "validation_refused": "audit: refused"},
]
AUDIT_PROMOTED = (True, True, False, False, True, True, True, True, False)   # what CAM Live actually did


def replay_audit(mode: str = "noise_aware", n_records: int = 24, tol: float = 0.1) -> Dict[str, Any]:
    """Replay the published live promotion attempts through CAM's per-run gate and through the lineage gate.
    The registry is updated with what each gate would have promoted (counterfactual trajectories after a block
    are unknown: every later attempt is judged on its recorded metrics)."""
    cam = CamRunGate(max_retention_drop=tol)
    reg = LineageRegistry()
    for f in AUDIT_FAMILIES:
        reg.register(Capability(f"agr/{f}", "policy", f, "decision_agreement", True, "proportion", n_records, tol))
    lg = LineageGate(reg, mode)
    rows = []
    last_run = None
    for att, actual in zip(AUDIT_ATTEMPTS, AUDIT_PROMOTED):
        if att["run"] != last_run:
            cam.new_run(att["run"])
            last_run = att["run"]
        ret = {f"agr/{f}": v for f, v in zip(AUDIT_FAMILIES, att["agr"])}
        val_reason = [att["validation_refused"]] if att["validation_refused"] else []
        # CAM: the refusal reasons of the rows marked "no" are partly validation, partly retention; validation is
        # injected as given, retention is recomputed by the replica
        d_cam = cam.decide(ret, {}, val_reason)
        d_lin = lg.decide(ret, validation_ok=not val_reason, validation_reasons=val_reason)
        reg.record(att["run"], att["ckpt"], ret, d_lin.promoted)
        rows.append({"run": att["run"], "ckpt": att["ckpt"], "agr": dict(ret), "cam_actual": actual,
                     "cam_replica": d_cam.promoted, "cam_baseline": "none (first attempt of run)"
                     if not d_cam.drops and not val_reason and d_cam.promoted else "previous promoted in run",
                     "cam_reasons": d_cam.reasons, "lineage": d_lin.promoted, "lineage_reasons": d_lin.reasons,
                     "lineage_drops": d_lin.drops})
    return {"mode": mode, "n_records": n_records, "tol": tol, "rows": rows,
            "registry_head": reg.head, "n_events": len(reg.events)}

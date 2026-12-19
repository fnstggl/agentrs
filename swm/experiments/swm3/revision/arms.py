"""The compared arms. All of them start from the SAME initial rule (fitted on the initial window by
``fit_initial_rule``) and see the same stream; each predicts before the label arrives, then observes it.

  swm_diagnose  the existing SWM conflict diagnosis: the REAL ``swm2.consolidation.model.diagnose`` called through
                ``swm2.revision.legacy`` every ``every`` cases; committing decisions are acted on (change -> refit
                the rule after t_change; missing condition -> add the exception; refuted -> refit on all data;
                latent condition -> mark latent), the others only change confidence
  bocpd_raw     standard BOCPD on the raw prediction error (Beta-Bernoulli segments); a detected change -> refit
                the rule on the data since the change
  bocpd_robust  the same with an outlier-robust likelihood
  bmre_full     the BMRE with probes and meta-learned priors (passed in)
  bmre_noprobe  the BMRE without active probes (same priors as bmre_full)
  bmre_noprior  the BMRE with probes and the default (hand-set) priors: no accumulated experience
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

from swm2.consolidation.model import ConsolidationConfig
from swm2.revision.change_point import BOCPD, BetaBernoulli, Robust
from swm2.revision.engine import BMRE, EngineConfig
from swm2.revision.evidence import Schema
from swm2.revision.hypotheses import (CategoricalRule, Mechanism, Threshold, fit_calibrated_threshold,
                                      fit_categorical, fit_threshold)
from swm2.revision.legacy import COMMITTING, SWM_TO_CAUSE, build_store, episode_features, legacy_decide
from swm2.revision.priors import Priors

Row = tuple[int, Mapping[str, Any], int, str]
ACCEPT = 0.88


def _plain(xy, f, thr, below):
    """A cheap refit for the baselines (they use the mode only; no calibration needed)."""
    n = max(1, len(xy))
    err = fit_threshold(xy, f)[2]
    return Threshold(f, thr, below, eps=min(0.15, max(0.01, (err + 1) / (n + 2))), widths=(5.0,))


def fit_initial_rule(rows: Sequence[Row], schema: Schema, calibrate: bool = True) -> Mechanism:
    """A satisficing rule learner (features in a fixed priority order; the first single-feature rule with in-sample
    accuracy >= ACCEPT is taken, else the most accurate one). This is the learned rule SWM starts from.
    ``calibrate=False``: the baselines' cheap refits (same rule, no calibration posterior)."""
    xy = [(x, y) for _, x, y, _ in rows]
    fit = fit_calibrated_threshold if calibrate else _plain
    n = max(1, len(xy))
    best = None
    for f in schema.numeric:
        thr, below, err = fit_threshold(xy, f)
        if 1 - err / n >= ACCEPT:
            return fit(xy, f, thr, below)
        if best is None or err < best[0]:
            best = (err, "num", f, thr, below)
    for f in schema.categorical:
        pos, err = fit_categorical(xy, f)
        if 0 < len(pos) < len(schema.categorical[f]) and 1 - err / n >= ACCEPT:
            return CategoricalRule(f, pos, eps=min(0.15, max(0.01, (err + 1) / (n + 2))))
        if 0 < len(pos) < len(schema.categorical[f]) and (best is None or err < best[0]):
            best = (err, "cat", f, pos, None)
    assert best is not None
    if best[1] == "num":
        return fit(xy, best[2], best[3], best[4])
    return CategoricalRule(best[2], best[3], eps=min(0.15, max(0.01, (best[0] + 1) / (n + 2))))


def _rule_info(rule: Mechanism) -> dict[str, Any]:
    return {"new_thr": getattr(rule, "thr", None), "new_feature": getattr(rule, "feature", None),
            "new_rule": rule.key(), "new_pos": sorted(getattr(rule, "pos", ()) or ())}


class Arm:
    name = "arm"

    def predict(self, x: Mapping[str, Any], t: int) -> float:
        raise NotImplementedError

    def observe(self, t: int, x: Mapping[str, Any], y: int, src: str, probe_fn=None) -> None:
        raise NotImplementedError

    def model_at(self, t: int) -> Callable[[Mapping[str, Any], int], float]:
        return self.predict

    def diagnosis(self) -> dict[str, Any]:
        raise NotImplementedError

    commits: list[dict[str, Any]]
    probes_used: int = 0


# ================================================================================================ SWM diagnose
class SWMArm(Arm):
    name = "swm_diagnose"

    def __init__(self, schema: Schema, init_rows: Sequence[Row], rule: Mechanism, every: int = 20,
                 cfg: ConsolidationConfig | None = None):
        self.schema, self.rule, self.every = schema, rule, every
        self.cfg = cfg or ConsolidationConfig()
        self.rows: list[Row] = list(init_rows)
        self.win_start = 0
        self.exceptions: dict[str, dict[str, str]] = {}  # feature -> value -> "approve" | "reject"
        self.latent = False
        self.commits = []
        self.decisions: list[dict[str, Any]] = []
        self.n = 0
        self.pending_refit: int | None = None

    def _exc_out(self, x: Mapping[str, Any]) -> str | None:
        if not self.exceptions:
            return None
        f = episode_features(x, "", self.schema, self.rule)
        for feat, vals in self.exceptions.items():
            v = f.get(feat)
            if v is not None and v in vals:
                return vals[v]
        return None

    def predict(self, x, t):
        e = self._exc_out(x)
        if e is not None:
            return 0.98 if e == "approve" else 0.02
        return self.rule.p1(x, t)

    def observe(self, t, x, y, src, probe_fn=None):
        self.rows.append((t, x, y, src))
        self.n += 1
        if self.pending_refit is not None:
            after = [r for r in self.rows if r[0] >= self.pending_refit]
            if len(after) >= 15:
                self.rule = fit_initial_rule(after, self.schema, calibrate=False)
                self.pending_refit = None
                if self.commits:
                    self.commits[-1].update(_rule_info(self.rule))
        if self.n % self.every == 0 and self.pending_refit is None:
            self._check(t)

    def _check(self, t: int) -> None:
        rows = [r for r in self.rows if r[0] >= self.win_start]
        store = build_store(rows, self.schema, self.rule)
        wn = {f: sorted(v) for f, v in self.exceptions.items()}
        d, info = legacy_decide(store, self.rule, wn, self.cfg)
        rec = {"t": t, "kind": d.kind, "feature": d.feature, "values": list(d.values), "t_change": d.t_change,
               "branch": info["branch"]}
        self.decisions.append(rec)
        if d.kind not in COMMITTING:
            return
        self.commits.append({"t": t, "cause": SWM_TO_CAUSE[d.kind], "kind": d.kind, "feature": d.feature,
                             "values": list(d.values), "t_change": d.t_change})
        if d.kind == "environment_changed":
            self.win_start = int(d.t_change)
            self.exceptions = {}
            after = [r for r in self.rows if r[0] >= self.win_start]
            if len(after) >= 15:
                self.rule = fit_initial_rule(after, self.schema, calibrate=False)
            else:
                self.pending_refit = self.win_start
            self.commits[-1].update(_rule_info(self.rule))
        elif d.kind in ("missing_condition", "overgeneralized"):
            for v in d.values:
                self.exceptions.setdefault(d.feature, {})[v] = d.alt_by_value.get(v, "reject")
        elif d.kind == "refuted":
            self.rule = fit_initial_rule(rows, self.schema, calibrate=False)
            self.exceptions = {}
            self.commits[-1].update(_rule_info(self.rule))
        elif d.kind == "latent_condition":
            self.latent = True

    def diagnosis(self):
        if self.commits:
            c = self.commits[0]
            return {"cause": c["cause"], "p": None, "t": c["t"], "committed": True, "kind": c["kind"]}
        last = self.decisions[-1]["kind"] if self.decisions else "consistent"
        return {"cause": SWM_TO_CAUSE[last], "p": None, "t": None, "committed": False, "kind": last}


# ================================================================================================ BOCPD
class BOCPDArm(Arm):
    def __init__(self, schema: Schema, init_rows: Sequence[Row], rule: Mechanism, robust: bool = False,
                 hazard: float = 1 / 250, threshold: float = 0.7):
        self.name = "bocpd_robust" if robust else "bocpd_raw"
        self.schema, self.rule, self.robust, self.hazard, self.threshold = schema, rule, robust, hazard, threshold
        self.rows: list[Row] = list(init_rows)
        self.seg_start = 0
        self.commits = []
        self.pending: int | None = None
        self._reset(init_rows)

    def _model(self):
        m = BetaBernoulli(1.0, 15.0)
        return Robust(m, 0.1) if self.robust else m

    def _err(self, x, y, t) -> int:
        return int((self.rule.p1(x, t) >= 0.5) != (y == 1))

    def _reset(self, rows: Sequence[Row]) -> None:
        self.cp = BOCPD(self._model(), hazard=self.hazard)
        for t, x, y, _ in rows:
            self.cp.update(self._err(x, y, t), t)

    def predict(self, x, t):
        return self.rule.p1(x, t)

    def observe(self, t, x, y, src, probe_fn=None):
        self.rows.append((t, x, y, src))
        if self.pending is not None:
            after = [r for r in self.rows if r[0] >= self.pending]
            if len(after) >= 15:
                self.rule = fit_initial_rule(after, self.schema, calibrate=False)
                self.commits[-1].update(_rule_info(self.rule))
                self._reset(after)
                self.seg_start = self.pending
                self.pending = None
            return
        self.cp.update(self._err(x, y, t), t)
        if self.cp.alarm(self.seg_start, 5, self.threshold):
            t_cp = self.cp.map_start()
            self.commits.append({"t": t, "cause": "H3", "t_change": t_cp})
            self.pending = t_cp

    def diagnosis(self):
        if self.commits:
            return {"cause": "H3", "p": None, "t": self.commits[0]["t"], "committed": True}
        return {"cause": "H0", "p": None, "t": None, "committed": False}


# ================================================================================================ BMRE
class BMREArm(Arm):
    def __init__(self, name: str, schema: Schema, init_rows: Sequence[Row], rule: Mechanism, priors: Priors,
                 probes: Sequence = (), use_probes: bool = True, cfg: EngineConfig | None = None):
        self.name = name
        cfg = cfg or EngineConfig()
        cfg.probes = use_probes
        self.engine = BMRE(schema, rule, init_rows, priors=priors, cfg=cfg,
                           probe_set=list(probes) if use_probes else [])

    @property
    def commits(self):
        return self.engine.commits

    @property
    def probes_used(self):
        return self.engine.probes_used

    def predict(self, x, t):
        return self.engine.predict(x, t)

    def observe(self, t, x, y, src, probe_fn=None):
        self.engine.observe(t, x, y, src, probe_fn)

    def model_at(self, t):
        m = self.engine.model_at(t)
        return m.p1

    def diagnosis(self):
        return self.engine.diagnosis()

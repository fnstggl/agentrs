"""The Bayesian Mechanism Revision Engine (BMRE), online.

Per observation: the active version predicts BEFORE the label is seen (``predict``); then ``observe`` logs the
label with that sealed prediction, credits every live hypothesis prospectively, updates the monitors (robust
BOCPD over the conditional mechanism's predictions; BOCPD over the inputs) and the incumbent's calibration.

At checkpoints (every ``checkpoint_every`` observations, or early when the conditional monitor alarms) and only
when the segment holds contested observations: proposers (fold 0 only) add candidate explanations, the posterior
over causes is formed (with ``unknown``), and the policy picks the minimum-expected-loss action. If no revision is
committable and probes are permitted, the probe with the largest expected information gain about the cause is
bought while its value of information exceeds its cost. A committed revision writes an immutable version to the
registry (or re-activates an archived one, or changes a source's reliability), resets the hypothesis set and, for a
regime change, starts a new segment at the estimated change time.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Any, Callable, Mapping, Sequence

from .change_point import BOCPD, ConditionalFlip, InputMarginal, Robust
from .evidence import AUDIT, EvidenceLog, Obs, Schema
from .experiment_design import Probe, cause_predictions, choose_probe, value_of_information
from .hypotheses import (OFFSETS, Hypothesis, Latent, Mechanism, Piecewise, Threshold, WithException,
                         final_segment, primary_cause, unshare)
from .observation_model import ObservationModel
from .posterior import Posterior
from .priors import Priors
from .proposals import ProposalContext, Proposer, make_binner, unknown_hypothesis
from .registry import Registry
from .revision_policy import Policy, final_label


@dataclasses.dataclass
class EngineConfig:
    checkpoint_every: int = 10
    probes: bool = True
    max_probes: int = 20
    probes_per_checkpoint: int = 3
    probe_cost_loss: float = 0.01
    min_eig: float = 0.02
    commit_max: float = 0.2
    min_contested: int = 2
    propose_every: int = 20  # proposals at most this often unless >= 2 new contested cases or an alarm
    probe_top: int = 8
    alarm_threshold: float = 0.5
    unknown: bool = True


class BMRE:
    def __init__(self, schema: Schema, initial: Mechanism, init_rows: Sequence[tuple[int, Mapping[str, Any], int, str]],
                 priors: Priors | None = None, cfg: EngineConfig | None = None,
                 probe_set: Sequence[Probe] | None = None):
        self.schema = schema
        self.priors = priors.copy() if priors is not None else Priors()
        self.cfg = cfg or EngineConfig()
        self.probe_set = list(probe_set or [])
        self.log = EvidenceLog()
        self.registry = Registry()
        self.obs_model = ObservationModel(schema.sources, base=self.priors.eta_base,
                                          elevated=self.priors.eta_elevated)
        self.rel = self.obs_model.state()
        vid = self.registry.add(initial, parent=None, kind="initial", t=0, cause="H0", activate_from=0,
                                provenance={"fitted_on": len(init_rows)})
        self._set_incumbent(vid)
        self.seg_start = 0
        self.input_noted = -1
        self.post = Posterior(self.priors)
        self.policy = Policy(commit_max=self.cfg.commit_max, probe_cost=self.cfg.probe_cost_loss)
        hz = min(0.05, max(1e-4, self.priors.change_rate))
        self.cond_cp = BOCPD(Robust(ConditionalFlip(), 0.05), hazard=hz, max_runs=40)
        self.binner = make_binner(schema)
        self._in_feats = list(schema.numeric) + list(schema.categorical)
        sizes = [10] * len(schema.numeric) + [len(v) for v in schema.categorical.values()]
        self.input_cp = BOCPD(InputMarginal(sizes), hazard=hz, max_runs=40)
        self.commits: list[dict[str, Any]] = []
        self.rel_events: list[dict[str, Any]] = []
        self.history: list[dict[str, Any]] = []
        self.probes_used = 0
        self.probe_log: list[dict[str, Any]] = []
        self.last_ckpt = -10**9
        self.last_prop = -10**9
        self.last_prop_contested = 0
        self.last_cp: dict[str, float] = {}
        self.t_now = 0
        self.n_stream = 0
        self.t_stream0: int | None = None  # time of the first stream observation (the rule was fitted before it)
        for t, x, y, src in init_rows:
            self._ingest(t, x, y, src, kind="init")

    # ------------------------------------------------------------------------------------------ incumbent
    def _set_incumbent(self, vid: str) -> None:
        m = unshare(self.registry.get(vid).mechanism())
        m.shared = True
        self.inc, self.inc_vid = m, vid

    def predict(self, x: Mapping[str, Any], t: int) -> float:
        """P(y = 1 | x, t) of the version in force (sealed before the label arrives)."""
        return self.inc.p1(x, t)

    def model_at(self, t: int) -> Mechanism:
        """The registry's version valid at time t (retention queries about old regimes)."""
        v = self.registry.version_at(t)
        return v.mechanism() if v is not None else self.inc

    # ------------------------------------------------------------------------------------------ observations
    def _codes(self, x: Mapping[str, Any]) -> tuple[int, ...]:
        out = []
        for f in self._in_feats:
            b = self.binner(f, x)
            out.append(b if isinstance(b, int) else self.schema.categorical[f].index(b))
        return tuple(out)

    def _ingest(self, t: int, x: Mapping[str, Any], y: int, src: str, kind: str = "stream") -> Obs:
        p_true = self.inc.p1(x, t)
        p_obs = self.rel.p_obs(p_true, src, t)
        o = self.log.add(t, x, y, src, pred=p_true, kind=kind)
        self.post.step(o, p_true)
        self.cond_cp.update((y, p_obs), t)
        if kind != "probe":
            self.input_cp.update(self._codes(x), t)
        _, w_clean, eta = self.rel.loglik_and_update(p_true, y, src, t)
        self.inc.observe(o.x, t, y, w_clean, eta)
        return o

    def observe(self, t: int, x: Mapping[str, Any], y: int, src: str,
                probe_fn: Callable[[Mapping[str, Any]], int] | None = None) -> None:
        self.t_now = t
        self.n_stream += 1
        if self.t_stream0 is None:
            self.t_stream0 = t
        self._ingest(t, x, y, src)
        due = self.n_stream % self.cfg.checkpoint_every == 0
        if not due and t - self.last_ckpt >= 5 and self.cond_cp.alarm(self.seg_start, 5, self.cfg.alarm_threshold):
            due = True
        if due:
            self._checkpoint(t, probe_fn)

    # ------------------------------------------------------------------------------------------ checkpoint
    def p_input_shift(self) -> float:
        return self.input_cp.p_start_after(max(self.input_noted, self.seg_start) + 10)

    def _incumbent_hyp(self) -> Hypothesis:
        return Hypothesis("H0|incumbent", "H0", self.inc, self.rel, 0.0, self.seg_start)

    def cause_posterior(self) -> dict[str, float]:
        return self.post.cause_posterior(self.p_input_shift())

    def _checkpoint(self, t: int, probe_fn) -> None:
        self.last_ckpt = t
        n_cont = len(self.log.contested(self.seg_start, t + 1))
        alarm = self.cond_cp.alarm(self.seg_start, 5, self.cfg.alarm_threshold)
        since = t - self.last_prop
        fresh = since >= self.cfg.propose_every or (since >= 10 and (n_cont - self.last_prop_contested >= 3 or alarm))
        if n_cont >= self.cfg.min_contested and fresh:
            self.last_prop, self.last_prop_contested = t, n_cont
            arch = [(v.vid, unshare(v.mechanism())) for v in self.registry.versions() if v.vid != self.inc_vid]
            ctx = ProposalContext(self.log, self.schema, self.inc, self.seg_start, t, self.priors, self.obs_model,
                                  archived=arch, cp_hints=self.cond_cp.likely_starts(self.seg_start + 5),
                                  known=frozenset(self.post.items), min_t0=self.t_stream0 or 0)
            new = Proposer(ctx).all()
            if self.cfg.unknown:
                u = unknown_hypothesis(ctx)
                if not self.post.has(u.hid):
                    new.append(u)
            past = self.log.window(self.seg_start, t + 1)
            for h in new:
                if not self.post.has(h.hid):
                    self.post.add(h, self.obs_model.state(), past, lambda o: self.inc.p1(o.x, o.t))
            self.post.prune(t)
        cp = self.cause_posterior()
        dec = self.policy.decide(cp)
        if (not dec["commit"] and self.cfg.probes and probe_fn is not None and self.probe_set
                and self.post.items):
            dec, cp = self._probe(t, probe_fn, cp, dec)
        self.last_cp = cp
        self.history.append({"t": t, "top": dec["cause"], "p": round(dec["p_cause"], 4), "action": dec["action"],
                             "commit": dec["commit"], "n_hyp": len(self.post), "probes": self.probes_used})
        if dec["commit"]:
            self._commit(dec, cp, t)

    def _probe(self, t, probe_fn, cp, dec):
        done: list[str] = []
        for _ in range(self.cfg.probes_per_checkpoint):
            if self.probes_used >= self.cfg.max_probes:
                break
            w0, ws = self.post.weights()
            weighted = [(s.hyp, w) for s, w in ws[: self.cfg.probe_top]] + [(self._incumbent_hyp(), w0)]
            pr, g = choose_probe(weighted, self.probe_set, t, exclude=done)
            if pr is None or g < self.cfg.min_eig:
                break
            cpred = cause_predictions(weighted, pr.x, t)
            post_c = {c: v[0] for c, v in cpred.items()}
            p1c = {c: v[1] for c, v in cpred.items()}
            voi = value_of_information(post_c, p1c, self.policy.min_loss)
            # gather evidence while the decision is still costly (expected value of perfect information = current
            # minimal expected loss) and the probe is informative; the myopic one-step VOI is logged, not used as
            # the gate: it is often 0 when two or more probes are needed to change the decision
            if self.policy.min_loss(post_c) < self.cfg.probe_cost_loss * pr.cost:
                break
            y = int(probe_fn(pr.x))
            self.probes_used += 1
            done.append(pr.key())
            self.probe_log.append({"t": t, "x": {k: v for k, v in pr.x.items() if not k.startswith("_")}, "y": y,
                                   "eig": round(g, 4), "voi": round(voi, 4)})
            self._ingest(t, pr.x, y, AUDIT, kind="probe")
            cp = self.cause_posterior()
            dec = self.policy.decide(cp)
            if dec["commit"]:
                break
        return dec, cp

    # ------------------------------------------------------------------------------------------ commit
    def _commit(self, dec: Mapping[str, Any], cp: Mapping[str, float], t: int) -> None:
        cause = dec["cause"]
        prim = primary_cause(cause)
        best = self.post.best_of(cause)
        rec: dict[str, Any] = {"t": t, "cause": cause, "p": round(cp.get(cause, 0.0), 4), "action": dec["action"],
                               "p_action": round(dec["p_action"], 4), "probes_before": self.probes_used}
        if best is None:
            return
        h = best.hyp
        rec.update({k: v for k, v in h.meta.items() if isinstance(v, (int, float, str)) or v is None})
        rec["hid"] = h.hid
        if prim == "H2":
            vid = self.registry.add(h.mech, parent=self.inc_vid, kind="exception", t=t, cause=cause,
                                    activate_from=self.seg_start, provenance=h.provenance)
            self._set_incumbent(vid)
        elif prim == "H1":
            vid = self.registry.add(self._refined(h.mech, self.seg_start, t), parent=self.inc_vid, kind="replace",
                                    t=t, cause=cause,
                                    activate_from=self.seg_start, provenance=h.provenance)
            self._set_incumbent(vid)
        elif prim == "H3":
            t0 = int(h.meta.get("t0", t))
            if h.meta.get("kind") == "reactivate":
                vid = str(h.meta["reactivate"])
                self.registry.reactivate(vid, t0, t)
                rec["reactivated"] = vid
            else:
                t_new = int(h.meta.get("t1", t0)) if h.meta.get("kind") == "gradual" else t0
                new = self._refined(final_segment(h.mech, max(t, t_new)), t_new, t)
                vid = self.registry.add(new, parent=self.inc_vid, kind="regime", t=t, cause=cause,
                                        activate_from=t_new, provenance=h.provenance)
                rec["new_thr"] = getattr(new, "thr_eff", None)
                rec["old_thr"] = getattr(self.inc, "thr_eff", None)
                t0 = t_new
            self._set_incumbent(vid)
            self.seg_start = t0
        elif prim == "H5":
            vid = self.registry.add(h.mech, parent=self.inc_vid, kind="latent", t=t, cause=cause,
                                    activate_from=self.seg_start, provenance=h.provenance)
            self._set_incumbent(vid)
        elif prim == "H4":
            pass
        elif prim == "unknown":
            return
        if "H4" in cause.split("+"):
            scope = h.rel.scope or "all"
            srcs = list(self.schema.sources) if scope == "all" else [scope]
            eta = {}
            for s in srcs:
                eta[s] = h.rel.eta(s, t)
                self.obs_model.set_source_eta(s, eta[s])
            old = self.rel
            self.rel = self.obs_model.state()
            for s, c in old.base.items():
                if s not in srcs:
                    self.rel.base[s] = list(c)
            rec["eta"] = {s: round(v, 4) for s, v in eta.items()}
            rec["scope"] = scope
            self.rel_events.append({"t": t, "scope": scope, "onset": h.rel.onset, "eta": rec["eta"]})
        rec["vid"] = self.inc_vid
        if not self.commits:
            self._cp_at_first = dict(cp)
        self.commits.append(rec)
        self.post = Posterior(self.priors)
        self.cond_cp.reset()
        self.last_prop, self.last_prop_contested = -10**9, 0
        for o in self.log.window(max(self.seg_start, t - 60), t + 1):
            p = self.rel.p_obs(self.inc.p1(o.x, o.t), o.source, o.t)
            self.cond_cp.update((o.y, p), o.t)

    def _refined(self, m: Mechanism, t_from: int, t: int) -> Mechanism:
        """A committed threshold rule gets the offset grid of an incumbent, fitted on its segment's data."""
        if not isinstance(m, Threshold):
            return m
        r = Threshold(m.feature, m.thr_eff, m.below, m.eps, m.widths, m.width_logw(), learn=True, offsets=OFFSETS)
        for o in self.log.window(t_from, t + 1):
            r.observe(o.x, o.t, o.y, 1.0, self.rel.eta(o.source, o.t))
        return r

    # ------------------------------------------------------------------------------------------ reports
    def diagnosis(self) -> dict[str, Any]:
        """The cause of the first committed revision, else the final MAP cause (or ``uncertain``)."""
        if self.commits:
            c = self.commits[0]
            return {"cause": c["cause"], "p": c["p"], "t": c["t"], "committed": True}
        cp = self.last_cp or self.cause_posterior()
        lab, p = final_label(cp)
        return {"cause": lab, "p": round(p, 4), "t": None, "committed": False}

    def report(self) -> dict[str, Any]:
        """What the meta-learner may read (the engine's own conclusions; no ground truth)."""
        if self.commits:
            cp = dict(getattr(self, "_cp_at_first", None) or {self.commits[0]["cause"]: 1.0})
        else:
            cp = self.last_cp or self.cause_posterior()
        etas = [self.rel.eta(s, self.t_now) for s in self.schema.sources
                if s not in self.obs_model.source_base]
        shifts = []
        for c in self.commits:
            if primary_cause(c["cause"]) == "H3" and c.get("new_thr") is not None and c.get("old_thr") is not None:
                f = getattr(self.registry.get(c["vid"]).snapshot, "feature", None)
                if f in self.schema.numeric:
                    lo, hi = self.schema.numeric[f]
                    shifts.append((c["new_thr"] - c["old_thr"]) / (hi - lo))
        return {"cause_posterior": cp, "n_changes": sum(primary_cause(c["cause"]) == "H3" for c in self.commits),
                "n_steps": self.n_stream, "eta_base": etas,
                "eta_elevated": [v for c in self.commits for v in (c.get("eta") or {}).values()],
                "exception_support": [c["support"] for c in self.commits if c.get("support") is not None],
                "shifts": shifts}

    def summary(self) -> dict[str, Any]:
        return {"diagnosis": self.diagnosis(), "commits": self.commits, "probes_used": self.probes_used,
                "final_cause_posterior": {k: round(v, 4) for k, v in (self.last_cp or {}).items()},
                "rel_events": self.rel_events, "registry": self.registry.as_dict(self.t_now + 1)}

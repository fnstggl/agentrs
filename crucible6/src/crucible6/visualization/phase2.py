"""Phase 2 development pilot in the Observatory (R1 round 4, WS-OBS): nested evaluation metrics, the pilot's own
statistics, and the labels that bind every Phase 2 figure.

An experiment is a "Phase 2 experiment" when its competence evaluations carry NESTED set metrics
(`metrics.sets.<set>.overall.<metric>` and `.by_mtype.<type>.<metric>`) and per-world records whose ids are
`<set>|<world>` with the world's mechanism type (`mtype`), as WS-EXP's Phase2Evaluator writes them
(experiments/discovery/phase2/phase2_pilot.py). Nothing here is computed differently from the pilot:

* a run group ("arm") is the run_start `condition`; its seeds are the runs' learner seeds; at a checkpoint TARGET the
  evaluation of a seed is the FIRST evaluation whose `targets` include it (phase2_pilot.evs_at);
* a value at (arm, target, set, metric[, type]) is the [seed, world] matrix of the per-world records of that set
  (and type); mean = nanmean; per-seed means; CI95 = the hierarchical bootstrap of evalx.l1a2 (worlds shared, seeds
  per arm; 2,000 resamples; NaN cells filled with the world mean) under the pilot's OWN stream labels
  (`phase2/<arm>@<target>/<set>/<metric>[/<type>]`, `.../vr` against the random arm at target 0, `.../vi` paired
  with the same seeds' initial checkpoint), so every number equals the pilot's results/summary.json exactly
  (tests/test_obs_phase2.py checks it on the real records and on a compact copy of them);
* generalisation gaps (held-out minus familiar, novel minus held-out) resample seeds jointly and each set's worlds
  independently with the pilot's seeded generator (phase2_pilot.gap_row);
* "learns at all" is the pilot's PROTOCOL section 8 rule (paired held-out return gain at the final target: CI95
  lower bound > 0 and every seed > 0); the screen is held-out caused minus random's, CI95 lower bound > 0.05.

Binding labels (DISCOVERY / RECOVERY rulings; every Phase 2 figure carries them, from the records where they can be
read there):
* DEVELOPMENT data (run_start phase; the pilot is not confirmatory);
* CAM adapter identity per arm from run_start.learner_version / run_config.extra.learner_version / the run
  directory's annotations.json (cam: adapter 5.0, defect C6-CAM-1; cam60: adapter 6.0); arms are never pooled and an
  arm mixing adapter versions is split by version;
* the declared signal (evaluator.signal "intake"): thermal, ignition, mixing and catalysis are "not reward-driven
  under the declared intake signal" (DECISION_LOG D6-101 ruling 1);
* familiar-layout results are never shown without the held-out results beside them (D6-101 ruling 3); the
  start-cell-moved condition is NOT MEASURED in the pilot's records;
* zero verified discoveries is shown as 0; an arm or checkpoint that was not run is NOT MEASURED (never drawn); a run
  without run_end is IN PROGRESS and only its existing checkpoints are drawn.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..benchmarks.statistical_analysis import bootstrap_ci
from ..evalx.l1a2 import hierarchical_replicates
from .figspec import (SLOTS, STATUS_IN_PROGRESS, STATUS_MEASURED, STATUS_NOT_MEASURED, FigureSpec, Panel, Series)

SETS = ("heldout", "familiar", "novel")
SET_TEXT = {"heldout": "held-out (unseen layouts, test-same)", "familiar": "familiar (training layouts)",
            "novel": "novel mechanisms (test-novel)"}
MTYPES = ("intake", "thermal", "ignition", "mixing", "catalysis")
TARGETS = (0, 1000, 3000, 10000, 30000, 100000, 300000, 1000000, 3000000, 10000000)
N_RESAMPLES = 2000
SCREEN_MARGIN = 0.05
CONTROL_ARMS = {"random": ("#7a7a7a", "dash"), "frozen": ("#9c9c9c", "dot"), "wm_dreamer_frozen": ("#4d4d4d", "dashdot")}
ARM_COLOR = {"cam": SLOTS[0], "cam60": SLOTS[6], "ppo": SLOTS[1], "wm_dreamer": SLOTS[5], "ppo_icm": SLOTS[4]}
ARM_ORDER = ("random", "frozen", "wm_dreamer_frozen", "ppo", "ppo_icm", "wm_dreamer", "cam", "cam60")
REACT_TYPES_INTAKE = ("intake",)      # primary manifestation rewarded by the intake signal (PHASE2_PILOT section 1)

# Cited rulings and review findings (text, source). They are applied only when the records satisfy the condition
# named with each; nothing here is a number.
RULING_OBJECTIVE = ("not reward-driven under the declared intake signal", "DECISION_LOG D6-101 ruling 1")
RULING_GENERALISATION = ("familiar-layout, start-cell-moved and held-out performance are reported side by side; a "
                         "training-pool gain alone is never reported as learning a mechanism",
                         "DECISION_LOG D6-101 ruling 3")
REVIEW = "WS-REV REV_PHASE2_PILOT (c6/rev-1)"
REVIEW_NOTES = {   # experiment id -> findings of the independent review that bind how its figures may be read
    "c6-phase2-dev-pilot-1": [
        "D3 power at this design (32 worlds per type, 3 seeds): the verdict detects only effects of about 0.15-0.20 "
        "above chance, so 0 verified discoveries adds little beyond the frozen-evaluation estimates (whose CI95 upper "
        "bounds of held-out caused minus random are <= 0.08 at every arm's final checkpoint except ppo_icm thermal) "
        f"({REVIEW} item 4)",
        "with 3 seeds the bootstrap sees about 2/3 of the between-seed variance: every CI is somewhat too narrow; "
        f"single passes at intermediate checkpoints are single looks among about 6 per arm ({REVIEW} item 3)",
        "ppo_icm thermal: its held-out 'caused' firings survive do(trigger actions := WAIT) in the verifier's "
        "ablation, so they are passive under the DISC_D3 v1 attribution (body heat of longer-lived agents), not its "
        f"own heating; no curiosity attribution is made ({REVIEW} item 1)",
        "wm_dreamer was tuned on development worlds of this family (amendment B): its numbers carry NO "
        f"held-out-competence claim and no inter-arm ranking ({REVIEW} item 2)",
        "every CAM comparison is CAM-baseline untuned at 1e6 transitions; PPO's budget is 10x the others' "
        f"({REVIEW} item 5)"],
}


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def target_label(t: int) -> str:
    if t == 0:
        return "init"
    for div, suf in ((1_000_000, "M"), (1_000, "k")):
        if t >= div and t % div == 0:
            return f"{t // div}{suf}"
    return str(t)


# ------------------------------------------------------------------------------------------------ detection
def nested_eval(e: dict) -> bool:
    """An evaluation view with WS-EXP's nested set metrics (`sets.<set>.overall`) and `<set>|<world>` per-world
    records that carry the world's mechanism type."""
    raw = (e.get("raw") or {}).get("metrics")
    pw = e.get("per_world") or []
    sets = raw.get("sets") if isinstance(raw, dict) else None
    return isinstance(sets, dict) and bool(sets) and all(isinstance(v, dict) and isinstance(v.get("overall"), dict)
                                                         for v in sets.values()) and bool(pw) and \
        all(isinstance(w, dict) and "|" in str(w.get("world_id", "")) and w.get("mtype") for w in pw)


def is_phase2_run(r) -> bool:
    return r.header is not None and any(nested_eval(e) for e in r.by_type("evaluation"))


def experiments(D) -> list:
    out = []
    for r in D.runs:
        if is_phase2_run(r) and r.experiment_id not in out:
            out.append(r.experiment_id)
    return out


# ------------------------------------------------------------------------------------------------ arms
def cam_identity(r) -> dict | None:
    """{version, label, defect, source} of a CAM run from its records (None for a non-CAM run)."""
    if r.header["architecture"]["family"] != "cam":
        return None
    raw = r.header.get("raw") or {}
    rc = raw.get("run_config") if isinstance(raw.get("run_config"), dict) else {}
    ex = rc.get("extra") if isinstance(rc.get("extra"), dict) else {}
    cands = [("run_start.learner_version", raw.get("learner_version")),
             ("run_config.extra.learner_version", ex.get("learner_version"))]
    if r.path is not None:
        ann = Path(r.path).parent / "annotations.json"
        try:
            if ann.is_file():
                cands.append(("annotations.json (post hoc)", (json.loads(ann.read_text()) or {}).get("cam_adapter")))
        except (OSError, ValueError):
            pass
    best = None
    for src, lv in cands:
        if not isinstance(lv, dict):
            continue
        label = lv.get("adapter_label")
        ver = canonical_adapter(label) if label else None
        if ver is None and lv.get("adapter_version") is not None:
            av = str(lv.get("adapter_version"))
            ver = "5.0" if av in ("1", "5.0") else canonical_adapter(av)
        if ver is not None and (best is None or (label and not best["label"])):
            best = {"version": ver, "label": label, "defect": lv.get("defect"), "source": src}
            if label:
                break
    if best is None:
        return {"version": None, "label": None, "defect": None, "source": "NOT RECORDED"}
    if best["defect"] is None:
        for _, lv in cands:
            if isinstance(lv, dict) and lv.get("defect"):
                best["defect"] = lv["defect"]
    return best


def canonical_adapter(label) -> str | None:
    """'5.0' / '6.0' from a recorded CAM adapter label ('v5.0 (stale ...)', 'CAM-baseline, adapter 6.0 (...)')."""
    if label is None:
        return None
    s = str(label)
    for v in ("5.0", "6.0"):
        if s == v or f"adapter {v}" in s or s.startswith(f"v{v}"):
            return v
    m = re.search(r"(\d+\.\d+)", s)
    return m.group(1) if m else s


@dataclass
class Arm:
    name: str
    family: str
    runs: dict = field(default_factory=dict)           # seed -> RunRecords
    evs: dict = field(default_factory=dict)            # seed -> [evaluation views, record order]
    cam: dict | None = None
    notes: list = field(default_factory=list)          # recorded caveats (from run_start)
    duplicates: list = field(default_factory=list)

    @property
    def in_progress(self) -> list:
        return sorted(r.run_id for r in self.runs.values() if r.end is None)

    @property
    def status(self) -> str:
        return STATUS_IN_PROGRESS if self.in_progress else "COMPLETED"

    @property
    def planned(self):
        vals = {(r.header.get("budget") or {}).get("agent_environment_transitions") for r in self.runs.values()}
        vals.discard(None)
        return max(vals) if vals else None

    @property
    def label(self) -> str:
        """Display label: the arm (run group) plus what the records say it is."""
        s = self.name
        if self.cam is not None:
            v = self.cam.get("version")
            if v == "5.0":
                d = self.cam.get("defect") or ""
                defect = re.match(r"\s*(C6-[A-Z]+-\d+)", d)
                s += f" (CAM-baseline adapter 5.0; defect {defect.group(1) if defect else 'recorded'})"
            elif v is not None:
                fixed = " ; C6-CAM-1 fixed" if "fixed" in str(self.cam.get("label") or "") else ""
                s += f" (CAM-baseline adapter {v}{fixed.replace(' ;', ';')})"
            else:
                s += " (CAM adapter NOT RECORDED)"
        elif self.name in CONTROL_ARMS:
            s += " (control)"
        if self.in_progress:
            s += " [IN PROGRESS]"
        return s

    @property
    def short(self) -> str:
        """Axis label: the arm plus its recorded CAM adapter identity (never shown without it)."""
        if self.cam is None:
            return self.name
        v = self.cam.get("version")
        if v == "5.0":
            d = re.match(r"\s*(C6-[A-Z]+-\d+)", self.cam.get("defect") or "")
            return f"{self.name} [CAM 5.0, {d.group(1) if d else 'defect recorded'}]"
        return f"{self.name} [CAM {v or 'adapter NOT RECORDED'}]"

    def style(self) -> tuple[str, str]:
        if self.name in CONTROL_ARMS:
            return CONTROL_ARMS[self.name]
        col = ARM_COLOR.get(self.name, SLOTS[7])
        return col, ("dash" if self.in_progress else "solid")

    def targets(self) -> list:
        """Checkpoint targets at which at least one seed has an evaluation, ascending."""
        have = {t for evs in self.evs.values() for e in evs for t in _targets(e)}
        return [t for t in TARGETS if t in have] + sorted(have - set(TARGETS))

    def final_target(self):
        """The largest target every seed has evaluated (a completed arm's final checkpoint); None if none."""
        common = None
        for evs in self.evs.values():
            have = {t for e in evs for t in _targets(e)}
            common = have if common is None else common & have
        return max(common) if common else None


def _targets(e) -> list:
    t = (e.get("raw") or {}).get("targets") or []
    return [int(x) for x in t if _num(x)]


def arms_of(D, exp: str) -> "OrderedDict[str, Arm]":
    arms = {}
    for r in D.runs_for(exp):
        if not is_phase2_run(r):
            continue
        cond = str(r.header["condition"])
        cam = cam_identity(r)
        seed = r.header.get("learner_seed")
        a = arms.setdefault(cond, Arm(cond, r.header["architecture"]["family"]))
        if a.cam is None and cam is not None:
            a.cam = cam
        elif cam is not None and a.cam is not None and cam.get("version") != a.cam.get("version"):
            # never pool adapter versions: the run goes to its own group
            key = f"{cond} (adapter {cam.get('version')})"
            a = arms.setdefault(key, Arm(key, r.header["architecture"]["family"], cam=cam))
        if seed in a.runs:
            keep = a.runs[seed]
            if r.run_id == f"{cond}-s{seed}" and keep.run_id != f"{cond}-s{seed}":
                a.duplicates.append(keep.run_id)
            else:
                a.duplicates.append(r.run_id)
                continue
        a.runs[seed] = r
        a.evs[seed] = [e for e in r.by_type("evaluation") if nested_eval(e)]
        raw = r.header.get("raw") or {}
        lv = raw.get("learner_version") or (((raw.get("run_config") or {}).get("extra") or {}).get("learner_version"))
        if isinstance(lv, dict):
            for k in ("hp_selection", "added_by"):
                if lv.get(k) and f"{k}: {lv[k]}" not in a.notes:
                    a.notes.append(f"{k}: {lv[k]}")
    order = {k: i for i, k in enumerate(ARM_ORDER)}
    return OrderedDict(sorted(arms.items(), key=lambda kv: (order.get(kv[0], len(order)), kv[0])))


# ------------------------------------------------------------------------------------------------ the pilot's statistics
def evs_at(arm: Arm, tgt) -> dict:
    """{seed: evaluation} of the seeds with an evaluation at `tgt` (the FIRST one whose targets include it)."""
    out = {}
    for s, evs in arm.evs.items():
        e = [x for x in evs if tgt in _targets(x)]
        if e:
            out[s] = e[0]
    return out


def per_world_matrix(evs: dict, set_name: str, metric: str, mtype: str | None = None) -> np.ndarray:
    """[S, W] per (seed, world) values (seeds ascending; worlds in record order), NaN where not recorded."""
    rows = []
    for s in sorted(evs):
        pw = [w for w in evs[s].get("per_world") or [] if str(w.get("world_id")).split("|")[0] == set_name]
        if mtype:
            pw = [w for w in pw if w.get("mtype") == mtype]
        rows.append([np.nan if not _num((w.get("metrics") or {}).get(metric)) else (w["metrics"][metric])
                     for w in pw])
    return np.asarray(rows, np.float64)


def _clean(x) -> np.ndarray:
    """phase2_pilot.boot's NaN handling: a NaN cell takes its world's mean over seeds (0 when the world has none)."""
    x = np.array(x, np.float64)
    if np.isnan(x).any():
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            col = np.nanmean(x, axis=0)
        x = np.where(np.isnan(x), np.where(np.isnan(col), 0.0, col)[None, :], x)
    return x


def boot(scores: dict, stream: str, n: int = N_RESAMPLES) -> tuple[dict, dict]:
    """phase2_pilot.boot: hierarchical replicates of every key's grand mean (NaN cells -> the key's world mean)."""
    clean = {k: _clean(x) for k, x in scores.items()}
    reps = hierarchical_replicates(clean, n, stream)
    out = {k: {"mean": float(np.mean(clean[k])), "ci95": [float(v) for v in bootstrap_ci(r)]} for k, r in reps.items()}
    return out, reps


def boot_diff(a_scores, b_scores, stream: str, n: int = N_RESAMPLES) -> dict:
    _, reps = boot({"a": a_scores, "b": b_scores}, stream, n)
    d = reps["a"] - reps["b"]
    return {"delta": float(np.nanmean(a_scores) - np.nanmean(b_scores)), "ci95": [float(v) for v in bootstrap_ci(d)]}


class Stats:
    """The pilot's comparisons for one Phase 2 experiment, computed on demand and cached (one report generation
    builds several figures, metrics.json and the per-experiment version from the same rows)."""

    def __init__(self, arms: "OrderedDict[str, Arm]"):
        self.arms = arms
        self._rows, self._gaps = {}, {}

    def row(self, arm: str, tgt: int, set_name: str, met: str, mt: str | None = None) -> dict | None:
        key = (arm, tgt, set_name, met, mt)
        if key not in self._rows:
            self._rows[key] = self._compare_row(arm, tgt, set_name, met, mt)
        return self._rows[key]

    def _compare_row(self, arm, tgt, set_name, met, mt) -> dict | None:
        A = self.arms[arm]
        evs = evs_at(A, tgt)
        if not evs:
            return None
        x = per_world_matrix(evs, set_name, met, mt)
        if x.size == 0:
            return None
        label = f"{arm}@{tgt}/{set_name}/{met}" + (f"/{mt}" if mt else "")
        with np.errstate(invalid="ignore"):
            row = {"n_seeds": len(evs), "n_worlds": int(x.shape[1]), "mean": float(np.nanmean(x)),
                   "per_seed": [float(np.nanmean(v)) for v in x], "seeds": sorted(evs),
                   "at": {str(s): evs[s].get("at_agent_environment_transitions") for s in sorted(evs)}}
        if len(evs) >= 2:
            b, _ = boot({"x": x}, f"phase2/{label}")
            row["ci95"] = b["x"]["ci95"]
        if arm != "random" and "random" in self.arms:
            rnd = evs_at(self.arms["random"], 0)
            if rnd:
                xr = per_world_matrix(rnd, set_name, met, mt)
                if xr.shape[1] == x.shape[1]:
                    row["vs_random"] = boot_diff(x, xr, f"phase2/{label}/vr")
                    row["vs_random"]["random_mean"] = float(np.nanmean(xr))
                    if met == "caused":
                        row["screen_pass"] = bool(len(evs) >= 2 and row["vs_random"]["ci95"][0] > SCREEN_MARGIN)
        init = evs_at(A, 0)
        if tgt != 0 and set(init) >= set(evs):
            x0 = per_world_matrix({s: init[s] for s in evs}, set_name, met, mt)
            d = x - x0
            row["vs_init_paired"] = {"delta": float(np.nanmean(d)), "per_seed": [float(np.nanmean(v)) for v in d]}
            if len(evs) >= 2:
                b, _ = boot({"d": d}, f"phase2/{label}/vi")
                row["vs_init_paired"]["ci95"] = b["d"]["ci95"]
        return row

    def gap(self, arm: str, tgt: int, set_a: str, set_b: str, met: str, mt: str | None = None) -> dict | None:
        """phase2_pilot.gap_row: mean(set_a) - mean(set_b), same seeds, different worlds."""
        key = (arm, tgt, set_a, set_b, met, mt)
        if key in self._gaps:
            return self._gaps[key]
        evs = evs_at(self.arms[arm], tgt)
        out = None
        if evs:
            xa = per_world_matrix(evs, set_a, met, mt)
            xb = per_world_matrix(evs, set_b, met, mt)
            if xa.size and xb.size:
                da, db = np.nanmean(xa, axis=1), np.nanmean(xb, axis=1)
                out = {"delta": float(np.mean(da - db)), "per_seed": [float(v) for v in da - db], "a": set_a,
                       "b": set_b, "n_seeds": len(evs)}
                if len(evs) >= 2:
                    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(
                        f"phase2/gap/{arm}/{tgt}/{set_a}/{set_b}/{met}/{mt}".encode()).digest()[:8], "little"))
                    S, Wa, Wb = xa.shape[0], xa.shape[1], xb.shape[1]
                    xa_f = np.where(np.isnan(xa), np.nanmean(xa), xa)
                    xb_f = np.where(np.isnan(xb), np.nanmean(xb), xb)
                    reps = np.empty(N_RESAMPLES)
                    for i in range(N_RESAMPLES):
                        si = rng.integers(0, S, S)
                        wa = rng.integers(0, Wa, Wa)
                        wb = rng.integers(0, Wb, Wb)
                        reps[i] = xa_f[np.ix_(si, wa)].mean() - xb_f[np.ix_(si, wb)].mean()
                    out["ci95"] = [float(v) for v in np.percentile(reps, [2.5, 97.5])]
        self._gaps[key] = out
        return out

    def learns_at_all(self, arm: str) -> dict | None:
        A = self.arms[arm]
        last = [t for t in TARGETS if evs_at(A, t)]
        if not last:
            return None
        row = self.row(arm, last[-1], "heldout", "return")
        vi = (row or {}).get("vs_init_paired")
        return {"final_target": last[-1], "n_seeds": (row or {}).get("n_seeds"), "return_vs_init": vi,
                "pass": bool(vi and vi.get("ci95") and vi["ci95"][0] > 0 and all(v > 0 for v in vi["per_seed"]))}

    def final_points(self) -> list:
        """[(arm, target, note)]: every arm's final checkpoint (largest target all its seeds reached; an arm in
        progress: its latest such target), plus an arm's evaluation at the largest target every COMPLETED arm reached
        when its own final target is larger (e.g. PPO at 1e6 beside its 1e7), for a matched-experience reading."""
        done = [a for a in self.arms.values() if not a.in_progress]
        common = None
        for a in done:
            have = set(a.targets())
            common = have if common is None else common & have
        matched = max(common) if common else None
        out = []
        for a in self.arms.values():
            ft = a.final_target()
            if ft is None:
                continue
            if matched is not None and ft > matched and evs_at(a, matched) and \
                    len(evs_at(a, matched)) == len(a.runs):
                out.append((a.name, matched, "matched budget"))
            out.append((a.name, ft, "IN PROGRESS: latest target all seeds reached" if a.in_progress else "final"))
        return out

    def matched_target(self):
        done = [a for a in self.arms.values() if not a.in_progress]
        common = None
        for a in done:
            have = {t for t in a.targets() if len(evs_at(a, t)) == len(a.runs)}
            common = have if common is None else common & have
        return max(common) if common else None


_CACHE: dict = {}


def stats_for(D, exp: str) -> Stats:
    """One Stats per (experiment, records) within a process."""
    arms = arms_of(D, exp)
    key = (exp, tuple(sorted((a, r.run_id, r.last_line_sha256) for a, A in arms.items() for r in A.runs.values())))
    st = _CACHE.get(key)
    if st is None:
        if len(_CACHE) > 8:
            _CACHE.clear()
        st = _CACHE[key] = Stats(arms)
    else:
        st.arms = arms                                   # same records; current RunRecords objects
    return st


# ------------------------------------------------------------------------------------------------ labels
def registry_counts(D, exp: str) -> dict:
    """Registry records of this experiment (learner_id '<exp>/<arm>' or one of its run ids)."""
    ids = {r.run_id for r in D.runs_for(exp)}

    def mine(x):
        lid = str(x.get("learner_id") or "")
        return lid in ids or lid.startswith(exp + "/")
    recs = [x for x in D.candidates.records + D.verified.records if mine(x)]
    rtype = lambda x: (x.get("extension") or {}).get("record_type") if isinstance(x.get("extension"), dict) else None
    outcomes = [x for x in recs if rtype(x) == "verification_outcome"]
    return {"verified_discoveries": sum(1 for x in D.verified_discoveries if mine(x)),
            "verification_outcomes": len(outcomes),
            "outcomes_by_status": dict(sorted(defaultdict(int, {s: sum(1 for x in outcomes if
                                                                      x.get("verification_status") == s)
                                                               for s in {x.get("verification_status")
                                                                         for x in outcomes}}).items())),
            "open_candidates": sum(1 for x in D.open_candidates if mine(x)),
            "registry_present": D.candidates.present or D.verified.present}


def declared_signal(arms) -> str | None:
    for A in arms.values():
        for evs in A.evs.values():
            for e in evs:
                sig = ((e.get("raw") or {}).get("evaluator") or {}).get("signal")
                if sig:
                    return str(sig)
    return None


def type_label(mt: str, signal: str | None) -> str:
    if signal == "intake" and mt not in REACT_TYPES_INTAKE:
        return f"{mt}: {RULING_OBJECTIVE[0]} ({RULING_OBJECTIVE[1]})"
    if signal == "intake":
        return f"{mt}: reward-driven under the declared intake signal"
    return f"{mt} (declared signal {signal or 'NOT RECORDED'})"


def labels(D, exp: str, st: Stats | None = None) -> list:
    """The label lines every figure that draws this Phase 2 experiment carries (notes; the key ones also in the
    caption and the series names)."""
    st = st or stats_for(D, exp)
    arms = st.arms
    phases = sorted({r.header["phase"] for A in arms.values() for r in A.runs.values()})
    out = [f"{'DEVELOPMENT DATA' if phases == ['development'] else 'PHASE ' + '/'.join(phases)}: {exp} "
           f"({max((len(A.runs) for A in arms.values()), default=0)} seeds per arm at most); not confirmatory."]
    cams = [A for A in arms.values() if A.cam is not None]
    for A in cams:
        c = A.cam
        txt = f"{A.name} = CAM-baseline adapter {c.get('version') or 'NOT RECORDED'} (recorded label " \
              f"'{c.get('label')}', from {c.get('source')})"
        if c.get("version") == "5.0":
            d = str(c.get("defect") or "")
            m = re.match(r"\s*(C6-[A-Z]+-\d+)\s*(\([^)]*\))?\s*:?\s*(.*)", d, re.S)
            txt += (f"; defect {m.group(1)}: {m.group(3)[:200]}" if m else
                    f"; defect: {d[:200] or 'recorded without text'}")
        out.append(txt + ".")
    if len(cams) > 1:
        out.append("CAM arms with different adapter versions are separate arms and are never pooled.")
    for A in arms.values():
        if A.in_progress:
            latest = {r.run_id: max([t for e in A.evs.get(s, []) for t in _targets(e)] or [0])
                      for s, r in A.runs.items()}
            out.append(f"{A.name} IN PROGRESS: {len(A.in_progress)} of {len(A.runs)} run(s) without run_end; only "
                       "the checkpoints that exist are drawn (latest evaluated target per run: "
                       + ", ".join(f"{k} {target_label(v)}" for k, v in sorted(latest.items())) + ").")
    sig = declared_signal(arms)
    if sig == "intake":
        out.append(f"Declared signal: intake. {', '.join(t for t in MTYPES if t not in REACT_TYPES_INTAKE)} are "
                   f"{RULING_OBJECTIVE[0]} ({RULING_OBJECTIVE[1]}): a reward-only learner's failure on them is "
                   "objective-limited, never 'cannot discover'.")
    rc = registry_counts(D, exp)
    if rc["registry_present"]:
        out.append(f"Verified discoveries: {rc['verified_discoveries']} ({rc['verification_outcomes']} verification "
                   f"outcomes in the experiment's registry: "
                   + (", ".join(f"{n} {s}" for s, n in rc["outcomes_by_status"].items()) or "none") + ").")
    else:
        out.append("Verified discoveries: 0 (no registry of this experiment found under the registry roots).")
    for A in arms.values():
        for n in A.notes:
            out.append(f"{A.name}: recorded {n}.")
        if A.planned and any(B.planned and A.planned > B.planned for B in arms.values()):
            out.append(f"{A.name}: planned budget {A.planned:,} transitions (run_config.max_transitions), larger "
                       "than other arms'.")
    out.append(f"{RULING_GENERALISATION[0][0].upper()}{RULING_GENERALISATION[0][1:]} ({RULING_GENERALISATION[1]}); "
               "the start-cell-moved condition is NOT MEASURED in this experiment's records.")
    out += [f"Review: {x}." for x in REVIEW_NOTES.get(exp, [])]
    return out


def caption(D, exp: str, st: Stats, what: str) -> dict:
    arms = st.arms
    seeds = "; ".join(f"{A.name}: {len(A.runs)} seed(s)" for A in arms.values())
    budgets = "; ".join(
        f"{A.name}: planned {A.planned:,}" if A.planned else f"{A.name}: planned NOT RECORDED" for A in arms.values())
    done = "; ".join(f"{A.name}: final target {target_label(A.final_target()) if A.final_target() is not None else '-'}"
                     f" ({A.status})" for A in arms.values())
    ev = {}
    for A in arms.values():
        for evs in A.evs.values():
            for e in evs[:1]:
                raw = e.get("raw") or {}
                for s, sid in ((raw.get("evaluation_distribution") or {}).get("sets") or {}).items():
                    ev[s] = sid
                epw = ((raw.get("evaluator") or {}).get("episodes_per_world") or {})
    nworlds = {}
    for A in arms.values():
        for evs in A.evs.values():
            for e in evs[:1]:
                for s in SETS:
                    nworlds[s] = sum(1 for w in e.get("per_world") or [] if str(w["world_id"]).startswith(s + "|"))
            break
        if nworlds:
            break
    evaluation = "; ".join(f"{SET_TEXT.get(s, s)}: {nworlds.get(s, '?')} worlds"
                           f"{', ' + str(epw.get(s)) + ' episodes each' if epw.get(s) else ''} (set {ev.get(s, '?')})"
                           for s in SETS if s in nworlds) if nworlds else None
    rc = registry_counts(D, exp)
    return {"conditions": ", ".join(A.label for A in arms.values()),
            "architectures": ", ".join(sorted({A.family for A in arms.values()})),
            "seeds": seeds, "budgets": f"{budgets} || {done}",
            "evaluation": f"frozen checkpoints; {evaluation}" if evaluation else None,
            "intervals": "95% hierarchical bootstrap over learner seeds x evaluation worlds (evalx.l1a2), 2,000 "
                         "resamples, the pilot's own stream labels (numbers equal results/summary.json); 3 seeds: "
                         "somewhat too narrow",
            "censoring": f"{sum(len(A.in_progress) for A in arms.values())} run(s) IN PROGRESS; not-run arms and "
                         "checkpoints are NOT MEASURED (not drawn); start-cell-moved NOT MEASURED",
            "phase": f"DEVELOPMENT DATA ({exp}; not confirmatory); verified discoveries "
                     f"{rc['verified_discoveries']}; {what}"}


# ------------------------------------------------------------------------------------------------ figures
FIGURES = OrderedDict([
    ("P2-01", ("phase2_learning_curves", "Phase 2: learning curves over checkpoints (held-out beside familiar)")),
    ("P2-02", ("phase2_familiar_vs_heldout", "Phase 2: familiar vs held-out vs novel at each arm's final checkpoint")),
    ("P2-03", ("phase2_by_mechanism_type", "Phase 2: held-out results per mechanism type")),
])


def _ci(row, key="ci95"):
    v = (row or {}).get(key)
    return (v[0], v[1]) if isinstance(v, list) and len(v) == 2 else (None, None)


def _fmt(v, d=3):
    return "n/a" if v is None else f"{v:.{d}f}"


def _hover(arm: Arm, tgt, row) -> str:
    lo, hi = _ci(row)
    vi = (row or {}).get("vs_init_paired") or {}
    vr = (row or {}).get("vs_random") or {}
    return (f"{arm.label} @ {target_label(tgt)} ({tgt:,}): mean {_fmt(row['mean'])} [{_fmt(lo)}, {_fmt(hi)}]; "
            f"{row['n_seeds']} seed(s) x {row['n_worlds']} worlds; per seed "
            + ", ".join(_fmt(v) for v in row["per_seed"])
            + (f"; vs init {_fmt(vi.get('delta'))} [{_fmt(_ci(vi)[0])}, {_fmt(_ci(vi)[1])}]" if vi else "")
            + (f"; vs random {_fmt(vr.get('delta'))} [{_fmt(_ci(vr)[0])}, {_fmt(_ci(vr)[1])}]" if vr else "")
            + "; transitions at the checkpoint: " + ", ".join(f"s{s} {v:,}" for s, v in row["at"].items()
                                                            if isinstance(v, int)))


def _curve(st: Stats, set_name: str, met: str, key: str | None = None, mt: str | None = None) -> list:
    series = []
    for A in st.arms.values():
        xs, ys, lo, hi, hov = [], [], [], [], []
        for t in A.targets():
            row = st.row(A.name, t, set_name, met, mt)
            if row is None:
                continue
            src = row if key is None else row.get(key)
            if src is None or not _num(src.get("mean" if key is None else "delta")):
                continue
            xs.append(target_label(t))
            ys.append(src["mean"] if key is None else src["delta"])
            l, h = _ci(src)
            lo.append(l)
            hi.append(h)
            hov.append(_hover(A, t, row))
        if xs:
            col, dash = A.style()
            series.append(Series("line", A.label, xs, ys, lo, hi, color=col, dash=dash, hover=hov, width=1.6))
    return series


def _row_out(fig: str, exp: str, A: Arm, t, set_name, met, mt, row, panel: str) -> dict:
    lo, hi = _ci(row)
    vi = row.get("vs_init_paired") or {}
    vr = row.get("vs_random") or {}
    return {"figure": fig, "experiment": exp, "panel": panel, "arm": A.name, "arm_label": A.label, "target": t,
            "set": set_name, "metric": met, "mtype": mt, "mean": row["mean"], "lo": lo, "hi": hi,
            "per_seed": row["per_seed"], "n_seeds": row["n_seeds"], "n_worlds": row["n_worlds"],
            "vs_init": vi.get("delta"), "vs_init_lo": _ci(vi)[0], "vs_init_hi": _ci(vi)[1],
            "vs_random": vr.get("delta"), "vs_random_lo": _ci(vr)[0], "vs_random_hi": _ci(vr)[1],
            "screen_pass": row.get("screen_pass"), "status": A.status}


def p2_01(D, exp: str, st: Stats) -> FigureSpec:
    gid, (fn, title) = "P2-01", FIGURES["P2-01"]
    xl = "checkpoint budget target (agent-environment transitions)"
    panels = [
        Panel(f"{SET_TEXT['heldout']}: return per agent-episode", xl, "return (intake / 16)",
              _curve(st, "heldout", "return"), categorical_x=True),
        Panel(f"{SET_TEXT['familiar']}: return per agent-episode, shown beside held-out ({RULING_GENERALISATION[1]})",
              xl, "return (intake / 16)", _curve(st, "familiar", "return"), categorical_x=True),
        Panel("held-out return minus the same seeds' initial weights (paired by seed and world)", xl, "difference",
              _curve(st, "heldout", "return", key="vs_init_paired"), categorical_x=True, hline=0.0),
        Panel("held-out caused rate (any type; the agent itself caused its world's primary manifestation)", xl,
              "caused rate", _curve(st, "heldout", "caused"), categorical_x=True)]
    for p in panels[1:]:
        for s_ in p.series:
            s_.show_legend = False
    rows = []
    for A in st.arms.values():
        for t in A.targets():
            for s, m in (("heldout", "return"), ("familiar", "return"), ("novel", "return"), ("heldout", "caused")):
                row = st.row(A.name, t, s, m)
                if row is not None:
                    rows.append(_row_out(gid, exp, A, t, s, m, None, row, "curve"))
    for p in panels:
        if p.empty:
            p.status, p.message = STATUS_NOT_MEASURED, "No nested-set evaluation records."
    status = STATUS_IN_PROGRESS if any(A.in_progress for A in st.arms.values()) else STATUS_MEASURED
    return FigureSpec(gid, fn, f"{title} [{exp}; DEVELOPMENT DATA]", status, panels,
                      caption(D, exp, st, "curves at every evaluated checkpoint target"), rows=rows,
                      notes=labels(D, exp, st))


def _point_label(A: Arm, t, note) -> str:
    return f"{A.short} @{target_label(t)}" + (" (matched)" if note == "matched budget" else "") + \
        (" [IN PROGRESS]" if A.in_progress else "")


def set_bars(st: Stats, points: list, met: str, sets=SETS) -> tuple[list, list]:
    """Grouped bars, one series per evaluation set, categories = (arm @ target)."""
    series, keep = [], []
    cols = {"heldout": SLOTS[0], "familiar": SLOTS[3], "novel": SLOTS[2]}
    for s in sets:
        xs, ys, lo, hi, hov = [], [], [], [], []
        for arm, t, note in points:
            A = st.arms[arm]
            row = st.row(arm, t, s, met)
            if row is None:
                continue
            xs.append(_point_label(A, t, note))
            ys.append(row["mean"])
            l, h = _ci(row)
            lo.append(l)
            hi.append(h)
            hov.append(f"{SET_TEXT[s]}: " + _hover(A, t, row))
            keep.append((A, t, s, met, row, note))
        if xs:
            series.append(Series("bar", SET_TEXT[s], xs, ys, lo, hi, color=cols[s], hover=hov))
    return series, keep


def p2_02(D, exp: str, st: Stats) -> FigureSpec:
    gid, (fn, title) = "P2-02", FIGURES["P2-02"]
    pts = st.final_points()
    s_ret, k1 = set_bars(st, pts, "return")
    s_cau, k2 = set_bars(st, pts, "caused")
    gx, gy, glo, ghi, ghov, grows = [], [], [], [], [], []
    for arm, t, note in pts:
        A = st.arms[arm]
        g = st.gap(arm, t, "heldout", "familiar", "return")
        if g is None:
            continue
        gx.append(_point_label(A, t, note))
        gy.append(g["delta"])
        l, h = _ci(g)
        glo.append(l)
        ghi.append(h)
        ghov.append(f"{A.label} @ {target_label(t)}: held-out minus familiar return {_fmt(g['delta'])} "
                    f"[{_fmt(l)}, {_fmt(h)}]; per seed " + ", ".join(_fmt(v) for v in g["per_seed"]))
        grows.append({"figure": gid, "experiment": exp, "panel": "gap", "arm": arm, "arm_label": A.label,
                      "target": t, "metric": "return", "gap": "heldout-familiar", "delta": g["delta"], "lo": l,
                      "hi": h, "per_seed": g["per_seed"], "status": A.status})
    panels = [Panel("return per agent-episode: held-out, familiar and novel side by side", "", "return",
                    s_ret, categorical_x=True),
              Panel("caused rate (any type): held-out, familiar and novel side by side", "", "caused rate", s_cau,
                    categorical_x=True),
              Panel("held-out minus familiar return (same seeds; seeds resampled jointly, worlds per set)", "",
                    "difference", [Series("bar", "held-out - familiar", gx, gy, glo, ghi, color="#666666",
                                          hover=ghov)] if gx else [], categorical_x=True, hline=0.0),
              Panel("start-cell moved (familiar layouts, new start cell)", status=STATUS_NOT_MEASURED,
                    message="NOT MEASURED: the pilot's evaluation records hold no start-cell-moved condition "
                            f"({RULING_GENERALISATION[1]} asks for it beside familiar and held-out).")]
    rows = [_row_out(gid, exp, A, t, s, m, None, row, f"sets ({note})") for A, t, s, m, row, note in k1 + k2] + grows
    for p in panels[:3]:
        if p.empty:
            p.status, p.message = STATUS_NOT_MEASURED, "No nested-set evaluation records."
    status = STATUS_IN_PROGRESS if any(A.in_progress for A in st.arms.values()) else STATUS_MEASURED
    return FigureSpec(gid, fn, f"{title} [{exp}; DEVELOPMENT DATA]", status, panels,
                      caption(D, exp, st, "each arm's final checkpoint (and the matched budget when its final is "
                                          "larger); familiar never shown alone"), rows=rows, notes=labels(D, exp, st))


def p2_03(D, exp: str, st: Stats) -> FigureSpec:
    gid, (fn, title) = "P2-03", FIGURES["P2-03"]
    sig = declared_signal(st.arms)
    pts = [(a, t, n) for a, t, n in st.final_points()]
    panels, rows = [], []
    rnd = st.arms.get("random")
    for mt in MTYPES:
        xs, ys, lo, hi, hov = [], [], [], [], []
        for arm, t, note in pts:
            A = st.arms[arm]
            row = st.row(arm, t, "heldout", "caused", mt)
            if row is None:
                continue
            xs.append(_point_label(A, t, note))
            ys.append(row["mean"])
            l, h = _ci(row)
            lo.append(l)
            hi.append(h)
            vr = row.get("vs_random") or {}
            hov.append(_hover(A, t, row) + (f"; screen (CI95 lower bound of caused - random > {SCREEN_MARGIN}): "
                                            f"{'PASS' if row.get('screen_pass') else 'not passed'}"
                                            if vr else ""))
            rows.append(_row_out(gid, exp, A, t, "heldout", "caused", mt, row, f"type {mt} ({note})"))
        ref = None
        if rnd is not None:
            r0 = st.row("random", rnd.final_target(), "heldout", "caused", mt) if rnd.final_target() is not None \
                else None
            ref = r0["mean"] if r0 else None
        panels.append(Panel(f"held-out caused rate, {type_label(mt, sig)}", "", "caused rate",
                            [Series("bar", "caused", xs, ys, lo, hi, color=SLOTS[0], hover=hov)] if xs else [],
                            categorical_x=True, hline=ref, hline_label="random arm" if ref is not None else None,
                            status=STATUS_MEASURED if xs else STATUS_NOT_MEASURED,
                            message=None if xs else "No per-type records."))
    z, zl, ylab = [], [], []
    for arm, t, note in pts:
        if arm == "random":
            continue
        A = st.arms[arm]
        zr, lr = [], []
        for mt in MTYPES:
            row = st.row(arm, t, "heldout", "caused", mt)
            vr = (row or {}).get("vs_random")
            zr.append(vr["delta"] if vr else None)
            lr.append(f"{vr['delta']:+.3f}\n[{vr['ci95'][0]:+.2f},{vr['ci95'][1]:+.2f}]"
                      + (" PASS" if row.get("screen_pass") else "") if vr and vr.get("ci95") else
                      (f"{vr['delta']:+.3f}" if vr else "n/a"))
        z.append(zr)
        zl.append(lr)
        ylab.append(_point_label(A, t, note))     # includes the CAM adapter identity
    if z:
        panels.append(Panel(f"held-out caused minus random (same worlds) with CI95; screen = lower bound > "
                            f"{SCREEN_MARGIN}", "", "", [Series("heatmap", "caused - random", list(MTYPES), ylab,
                                                                 z=z, zlabels=zl)]))
    status = STATUS_IN_PROGRESS if any(A.in_progress for A in st.arms.values()) else STATUS_MEASURED
    passes = sum(1 for r in rows if r.get("screen_pass"))
    notes = labels(D, exp, st) + [f"Screen passes at the points shown: {passes}."]
    return FigureSpec(gid, fn, f"{title} [{exp}; DEVELOPMENT DATA]", status, panels,
                      caption(D, exp, st, "per type, each arm's final checkpoint; types other than intake are "
                                          f"{RULING_OBJECTIVE[0]} ({RULING_OBJECTIVE[1]})"), rows=rows, notes=notes)


BUILDERS = OrderedDict([("P2-01", p2_01), ("P2-02", p2_02), ("P2-03", p2_03)])


def build_phase2(D) -> list:
    """The P2 figures of every Phase 2 experiment (latest first; at most 2 experiments)."""
    figs = []
    exps = experiments(D)[-2:]
    for exp in exps:
        st = stats_for(D, exp)
        for gid, b in BUILDERS.items():
            f = b(D, exp, st)
            if len(exps) > 1:
                f.gid, f.filename = f"{gid}-{exp}", f"{f.filename}_{re.sub(r'[^A-Za-z0-9]+', '_', exp)}"
            figs.append(f)
    return figs


# ------------------------------------------------------------------------------------------------ G09 / G13 panels
def g09_panels(D, exp: str) -> tuple[list, list, list]:
    """G09 for a Phase 2 experiment: held-out, familiar and novel side by side (D6-101 ruling 3) at the matched
    budget of the completed arms, every arm in progress at its own latest all-seed target (separate panel, labelled
    NOT experience-matched), with the pilot's numbers. Returns (panels, rows, notes)."""
    st = stats_for(D, exp)
    tm = st.matched_target()
    done = [(a, tm, "") for a, A in st.arms.items() if not A.in_progress and tm is not None and
            len(evs_at(A, tm)) == len(A.runs)]
    prog = [(a, A.final_target(), "in progress") for a, A in st.arms.items() if A.in_progress and
            A.final_target() is not None]
    panels, rows = [], []
    for met in ("caused", "return"):
        s, keep = set_bars(st, done, met)
        if s:
            panels.append(Panel(f"{exp}: {met} at matched budget {tm:,} transitions (completed arms); held-out "
                                "beside familiar and novel", "", met, s, categorical_x=True))
            rows += [{"figure": "G09", "experiment": exp, "metric": f"sets.{s_}.overall.{m}", "group": A.label,
                      "arm": A.name, "matched_budget": tm, "evaluated_at": sorted(set(row["at"].values())),
                      "completed": A.status, "mean": row["mean"], "lo": _ci(row)[0], "hi": _ci(row)[1],
                      "n_seeds": row["n_seeds"], "n_worlds": row["n_worlds"],
                      "method": "hierarchical bootstrap (seeds x worlds), the pilot's streams (= summary.json)"}
                     for A, _, s_, m, row, _ in keep]
    for met in ("caused", "return"):
        s, keep = set_bars(st, prog, met)
        if s:
            panels.append(Panel(f"{exp}: {met} of arms IN PROGRESS at their latest target all seeds reached (NOT "
                                "experience-matched)", "", met, s, categorical_x=True, status=STATUS_IN_PROGRESS))
            rows += [{"figure": "G09", "experiment": exp, "metric": f"sets.{s_}.overall.{m}", "group": A.label,
                      "arm": A.name, "matched_budget": None, "evaluated_at": sorted(set(row["at"].values())),
                      "completed": A.status, "mean": row["mean"], "lo": _ci(row)[0], "hi": _ci(row)[1],
                      "n_seeds": row["n_seeds"], "n_worlds": row["n_worlds"],
                      "method": "hierarchical bootstrap (seeds x worlds), the pilot's streams (= summary.json); "
                                "IN PROGRESS, not experience-matched"} for A, _, s_, m, row, _ in keep]
    return panels, rows, labels(D, exp, st)


def g13_panels(D, exp: str) -> tuple[list, list]:
    """G13 zero-shot generalisation for a Phase 2 experiment: held-out (test-same) and novel (test-novel) beside
    familiar (training layouts) at each arm's final checkpoint; adaptation NOT MEASURED."""
    st = stats_for(D, exp)
    pts = st.final_points()
    s, keep = set_bars(st, pts, "return")
    panels = []
    if s:
        panels.append(Panel(f"{exp}: zero-shot return on familiar, held-out (unseen layouts) and novel-mechanism "
                            "worlds (frozen checkpoints)", "", "return", s, categorical_x=True))
    g = []
    for arm, t, note in pts:
        for a_, b_ in (("heldout", "familiar"), ("novel", "heldout")):
            r = st.gap(arm, t, a_, b_, "return")
            if r is not None:
                g.append((arm, t, note, a_, b_, r))
    panels.append(Panel(f"{exp}: after controlled adaptation", status=STATUS_NOT_MEASURED,
                        message="NOT MEASURED: the pilot evaluates frozen checkpoints only (no adaptation condition)."))
    rows = [{"figure": "G13", "experiment": exp, "arm": A.name, "arm_label": A.label, "target": t, "distribution": s_,
             "condition": "zero_shot", "metric": "return", "mean": row["mean"], "lo": _ci(row)[0],
             "hi": _ci(row)[1], "n_seeds": row["n_seeds"], "n_worlds": row["n_worlds"]}
            for A, t, s_, _, row, _ in keep]
    rows += [{"figure": "G13", "experiment": exp, "arm": arm, "target": t, "gap": f"{a_}-{b_}", "metric": "return",
              "mean": r["delta"], "lo": _ci(r)[0], "hi": _ci(r)[1], "per_seed": r["per_seed"]}
             for arm, t, _, a_, b_, r in g]
    return panels, rows


# ------------------------------------------------------------------------------------------------ metrics.json block
def summary(D) -> dict:
    """metrics.json `phase2`: per experiment the arms (label, adapter, status, seeds, final target), the pilot's
    learns-at-all and screen results at the final checkpoints, the registry counts and the labels."""
    out = {}
    for exp in experiments(D):
        st = stats_for(D, exp)
        arms = {}
        for A in st.arms.values():
            ft = A.final_target()
            fin = {}
            if ft is not None:
                for s in SETS:
                    for m in ("return", "caused"):
                        row = st.row(A.name, ft, s, m)
                        if row is not None:
                            fin[f"{s}/{m}"] = {k: row.get(k) for k in ("mean", "ci95", "per_seed", "n_seeds",
                                                                       "n_worlds", "vs_init_paired", "vs_random")}
                g = st.gap(A.name, ft, "heldout", "familiar", "return")
                if g is not None:
                    fin["heldout-familiar/return"] = g
            arms[A.name] = {"label": A.label, "family": A.family, "status": A.status, "in_progress": A.in_progress,
                            "seeds": sorted(A.runs), "runs": sorted(r.run_id for r in A.runs.values()),
                            "cam_adapter": A.cam, "planned_budget": A.planned, "final_target": ft,
                            "targets": A.targets(), "recorded_notes": A.notes, "duplicates_ignored": A.duplicates,
                            "final": fin, "learns_at_all": st.learns_at_all(A.name),
                            "screen_passes_final": [mt for mt in MTYPES if ft is not None and
                                                    (st.row(A.name, ft, "heldout", "caused", mt) or {}).get(
                                                        "screen_pass")]}
        out[exp] = {"arms": arms, "registry": registry_counts(D, exp), "declared_signal": declared_signal(st.arms),
                    "matched_target": st.matched_target(), "labels": labels(D, exp, st),
                    "statistics": "the pilot's (phase2_pilot.compare_row / gap_row streams); equal to summary.json"}
    return out


def mentions(spec, D) -> list:
    """Phase 2 experiments a figure draws (its panel titles, series names, rows or caption mention the experiment id
    or one of its run ids)."""
    exps = experiments(D)
    if not exps:
        return []
    blob = json.dumps([[p.title for p in spec.panels], [s.name for p in spec.panels for s in p.series],
                       [s.hover for p in spec.panels for s in p.series], spec.rows, spec.caption], default=str)
    out = []
    for exp in exps:
        ids = [r.run_id for r in D.runs_for(exp) if r.run_id]
        if exp in blob or any(re.search(rf"(?<![\w-]){re.escape(i)}(?![\w-])", blob) for i in ids):
            out.append(exp)
    return out

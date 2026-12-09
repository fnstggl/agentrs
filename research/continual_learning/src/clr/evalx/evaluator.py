"""Independent evaluator (PROTOCOL §2, §4-5; DIRECTIVE Part 5 §11, §28).

The evaluator process holds the episode (training events, boundaries, capabilities with sealed targets and private
generator truth), the evaluator's own randomness (query order, canaries, subsets), scoring and every reference
snapshot. The learner runs in a separate OS process (clr.evalx.learner_proc) and receives only public training events
(x, y and declared public fields), `end_task` calls when the setting declares boundaries, and evaluation INPUTS.

Per evaluation row (after each hidden segment by default) the evaluator
  1. queries a fixed purity probe and records the learner's self-reported state digest,
  2. sends every evaluation input of every capability and split, plus canary queries, in ONE random permutation cut
     into mixed-context batches (capabilities interleaved inside a batch; randomised task order),
  3. sends a fixed per-capability subset again one sample at a time (single-sample queries),
  4. re-queries the purity probe and the digest (evaluation must not change the learner: evaluator-feedback check),
  5. scores R[t, i] per split (a capability with ANY failed query gets NaN + a failure record; never a substitute),
  6. records functional drift of every learned capability against its own just-learned outputs (§11 B),
  7. if the learner declares an integrity manifest: saves the learner state, recomputes the digests of the declared
     protected leaves itself (clr.verify hashing) and compares with the first registration and with the self-report.
Kill-and-restart persistence (E-B11): save -> SIGKILL -> fresh process -> load_state_dict -> identical query layout ->
bitwise and tolerance comparison, reported separately; training continues in the restored process.
Optional passes: fresh-learner reference (one fresh learner per segment, §11 D) and recovery under a declared budget
(§11 E).
"""
from __future__ import annotations

import dataclasses
import hashlib
import os
import shutil
import tempfile
import time
from typing import Any, Callable, Optional

import numpy as np

from ..core import score as core_score
from .accounting import measure_state_file, merge_cpu, underreport_check
from .episodes import public_spec
from .leakage import audit_episode, canary_test, make_canaries, segment_of_events
from .learner_proc import LearnerDied, LearnerError, LearnerHandle

SETTINGS = ("task_free", "boundaries", "oracle")


class EvalFailure(RuntimeError):
    """The run cannot continue (learner died, training step raised). The runner records FAILED.json."""


@dataclasses.dataclass
class LearnerSpec:
    factory: str                      # "module:qualname" importable in the learner process; called (public_spec, **kw)
    kwargs: dict = dataclasses.field(default_factory=dict)
    label: str = ""


@dataclasses.dataclass
class EvalConfig:
    setting: str = "boundaries"       # task_free | boundaries | oracle (oracle = diagnostic only, never end-to-end)
    eval_batch: int = 64              # mixed-context batch size
    eval_every_segments: int = 1
    schedule: str = "segments"        # rows after every segment | "eval_points": after Episode.eval_points (+ last)
    single_per_cap: int = 8           # items per capability re-queried one at a time per row (0 = off)
    curve_points: int = 8             # within-segment learning-curve points (as clr.core.RunConfig)
    purity_probe: int = 32
    canaries_per_row: int = 16
    persistence: tuple = ("mid", "final")
    fresh_reference: bool = True
    recovery_budget_events: int = 0   # §11 E: events of the capability's own teaching segment re-presented (0 = off)
    forgetting_tol: float = 0.005     # Level-3 mean-degradation milestone, used for E / H task-level failures
    persist_atol: float = 1e-12
    persist_rtol: float = 1e-12
    batch_atol: float = 0.0           # single-sample vs mixed-batch tolerance floor; the scale-aware part is
    batch_rtol: float = 1e-4          # rtol * max|output| (+ rtol * |y|): summation-order (BLAS blocking) noise at
                                      # float32 level is not a semantic dependence on batch composition. Learners
                                      # often upcast float32 results to float64, so the output dtype says nothing
                                      # about the arithmetic; bitwise / ulp statistics are reported separately.
    store_outputs: bool = True
    integrity_every_row: bool = True
    isolation: str = "auto"           # uid (root: learner runs as nobody) | process
    timeout_s: float = 900.0
    control: Optional[str] = None     # evaluator-side negative control: "shuffle_outcomes"
    measure_bytes: str = "every_row"  # evalx v1.4: evaluator-measured serialised state bytes: every_row | final | off
    budget_bytes: Optional[int] = None    # byte-matching rule: max measured bytes over rows must be <= budget
    budget_basis: str = "state"       # "state" (serialised, regenerable-excluded) | "strict" (+ declared regenerable)
    prequential_every: int = 0        # evalx v1.4: >0 = test-then-train loss on every k-th training event (E-B6 savings)
    diagnostics_probe: bool = False   # evalx v1.4 (R5-DEC-6): read-only diagnostics(x) on learned capabilities' inputs
    leak_answers_to: Optional[str] = None   # NEGATIVE-CONTROL ONLY: dump answer tables where a peeking learner can read

    def to_json(self) -> dict:
        d = dataclasses.asdict(self)
        d["persistence"] = list(self.persistence)
        return d

    @staticmethod
    def from_json(d: dict) -> "EvalConfig":
        d = dict(d)
        if "persistence" in d:
            d["persistence"] = tuple(d["persistence"])
        return EvalConfig(**d)


def _digest_rows(a: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a).reshape(len(a), -1)
    return np.array([hashlib.sha256(a[i].tobytes()).digest()[:16] for i in range(len(a))], dtype="S16")


def _yvar(c) -> Optional[float]:
    """Pooled per-dimension variance of the sealed targets (the denominator of clr.core.score's R^2)."""
    if c.kind == "classification":
        return None
    y = np.asarray(c.splits["sealed"][1], np.float64)
    y = y.reshape(len(y), -1)
    return float(((y - y.mean(axis=0)) ** 2).mean())


def _cap_tags(c) -> dict:
    """Evaluator-only scalar metadata of a capability (e.g. low_energy_task, task_type, phase, recurrence, novel,
    pool) for family-specific analyses of the raw results. Arrays (oracle / Bayes outputs, coefficients) are omitted.
    Results are evaluator outputs: they never reach the learner."""
    out = {}
    for k, v in (getattr(c, "private", None) or {}).items():
        if isinstance(v, (bool, int, float, str)) or v is None:
            out[str(k)] = v
        elif isinstance(v, (np.integer, np.floating, np.bool_)):
            out[str(k)] = v.item()
        elif isinstance(v, (list, tuple)) and len(v) <= 8 and all(
                isinstance(u, (bool, int, float, str, np.integer, np.floating)) or
                (isinstance(u, (list, tuple)) and len(u) <= 4) for u in v):
            out[str(k)] = [u.item() if isinstance(u, (np.integer, np.floating)) else
                           (list(u) if isinstance(u, tuple) else u) for u in v]
    return out


def _jsonable_small(d: dict, max_list: int = 4096) -> dict:
    """Scalar / short-list part of the episode's (evaluator-only) protocol description."""
    out = {}
    for k, v in d.items():
        if isinstance(v, (bool, int, float, str)) or v is None:
            out[str(k)] = v
        elif isinstance(v, dict):
            out[str(k)] = _jsonable_small(v, max_list)
        elif isinstance(v, (list, tuple)) and len(v) <= max_list:
            try:
                import json as _j
                _j.dumps(v)
                out[str(k)] = list(v)
            except TypeError:
                pass
    return out


def _ulp_max(a: np.ndarray, b: np.ndarray) -> Optional[int]:
    if a.dtype != b.dtype or a.dtype.kind != "f" or a.shape != b.shape or a.size == 0:
        return None
    from ..verify import ulp_distance
    return int(ulp_distance(a, b).max())


def _compare(a: np.ndarray, b: np.ndarray, atol: float, rtol: float) -> dict:
    """Bitwise identity and tolerance equality, reported separately (never conflated)."""
    if a.shape != b.shape:
        return {"shape_ok": False, "bitwise_all": False, "within_tol_all": False}
    n = len(a)
    a2, b2 = np.ascontiguousarray(a).reshape(n, -1), np.ascontiguousarray(b).reshape(n, -1)
    bit = (_digest_rows(a2) == _digest_rows(b2)) if a.dtype == b.dtype else np.zeros(n, bool)
    with np.errstate(invalid="ignore"):
        d = np.abs(a2.astype(np.float64) - b2.astype(np.float64))
        tol = (d <= atol + rtol * np.abs(b2.astype(np.float64))) | (np.isnan(a2) & np.isnan(b2))
    fin = d[np.isfinite(d)]
    return {"shape_ok": True, "n": n, "n_bitwise": int(bit.sum()), "bitwise_all": bool(bit.all()),
            "n_within_tol": int(tol.all(axis=1).sum()), "within_tol_all": bool(tol.all()),
            "max_abs": float(fin.max()) if fin.size else 0.0, "max_ulp": _ulp_max(a2, b2),
            "dtype": str(a.dtype), "atol": atol, "rtol": rtol}


class Evaluator:
    def __init__(self, episode: Any, learner: LearnerSpec, cfg: EvalConfig, eval_seed: int,
                 scratch: Optional[str] = None, log: Optional[Callable[[dict], None]] = None,
                 learner_log: Optional[str] = None, python: Optional[str] = None):
        if cfg.setting not in SETTINGS:
            raise ValueError(cfg.setting)
        self.ep, self.spec, self.cfg = episode, learner, cfg
        self.rng = np.random.default_rng(eval_seed)
        self.own_scratch = scratch is None
        self.scratch = scratch or tempfile.mkdtemp(prefix="clr-evalx-", dir="/tmp")
        os.makedirs(self.scratch, exist_ok=True)
        os.chmod(self.scratch, 0o755)
        self.log = log or (lambda d: None)
        self.learner_log = learner_log
        self.python = python
        self._handles: list[LearnerHandle] = []
        self.failures: list[dict] = []
        self.pids: list[int] = []

    # -----------------------------------------------------------------------------------------------------------------
    # learner process management
    # -----------------------------------------------------------------------------------------------------------------
    def _new_handle(self, tag: str) -> LearnerHandle:
        d = os.path.join(self.scratch, tag)
        h = LearnerHandle(d, isolation=self.cfg.isolation, timeout=self.cfg.timeout_s, python=self.python,
                          log_path=self.learner_log)
        h.tag = tag
        self._handles.append(h)
        h.start(self.spec.factory, self.spec.kwargs, self.pspec)
        self.pids.append(h.pid)
        return h

    def _tid(self, seg: int) -> Optional[int]:
        return seg if self.cfg.setting == "oracle" else None

    def _event(self, ev: dict, seg: int) -> dict:
        out = {k: ev[k] for k in ev}          # only x, y and declared public fields exist (audited)
        if self.cfg.setting == "oracle":
            out["task_id"] = seg
        return out

    # -----------------------------------------------------------------------------------------------------------------
    # queries
    # -----------------------------------------------------------------------------------------------------------------
    def _predict(self, h: LearnerHandle, X: np.ndarray, op: str = "predict", task_id: Optional[int] = None,
                 where: str = "") -> tuple[Optional[np.ndarray], np.ndarray]:
        """Batched predict. Returns (outputs or None, ok mask per row). A failing batch marks its rows not-ok and is
        recorded; nothing is substituted."""
        B = self.cfg.eval_batch if op == "predict" else max(len(X), 1)
        outs: list = []
        ok = np.ones(len(X), bool)
        for s in range(0, len(X), B):
            xb = X[s:s + B]
            try:
                y = h.call(op, x=xb, task_id=task_id)["y"]
                if len(y) != len(xb):
                    raise LearnerError(f"returned {len(y)} rows for {len(xb)} inputs")
                outs.append(y)
            except LearnerError as e:
                ok[s:s + B] = False
                outs.append(None)
                self.failures.append({"where": where, "op": op, "rows": [s, s + len(xb)], "error": str(e)[:600]})
        shapes = {o.shape[1:] for o in outs if o is not None}
        if len(shapes) > 1:
            self.failures.append({"where": where, "op": op, "error": f"inconsistent output shapes {shapes}"})
            return None, np.zeros(len(X), bool)
        if not shapes:
            return None, ok
        tail = shapes.pop()
        dt = np.result_type(*[o.dtype for o in outs if o is not None])
        Y = np.full((len(X),) + tail, np.nan if dt.kind == "f" else 0, dtype=dt if dt.kind == "f" else dt)
        for s, o in zip(range(0, len(X), B), outs):
            if o is not None:
                Y[s:s + len(o)] = o
        return Y, ok

    def _score(self, i: int, pred: np.ndarray, y: np.ndarray) -> float:
        c = self.caps[i]
        return float(core_score(c.kind, pred, y))

    def _item_outcome(self, i: int, pred: np.ndarray, y: np.ndarray) -> np.ndarray:
        if self.caps[i].kind == "classification":
            lab = pred if pred.ndim == 1 else pred.argmax(axis=1)
            return (lab == y).astype(np.float32)
        p2, y2 = pred.reshape(len(pred), -1), np.asarray(y, np.float64).reshape(len(y), -1)
        return ((p2 - y2) ** 2).mean(axis=1).astype(np.float32)

    # -----------------------------------------------------------------------------------------------------------------
    def run(self) -> dict:
        """Run the episode; the evaluator-owned scratch directory is removed whether the run succeeds or fails."""
        try:
            return self._run()
        finally:
            for hh in self._handles:              # no learner process outlives its evaluation
                hh.kill()
            if self.own_scratch:
                shutil.rmtree(self.scratch, ignore_errors=True)

    def _run(self) -> dict:
        t_start = self._t_start = time.time()
        ep, cfg = self.ep, self.cfg
        self.audit = audit_episode(ep, task_identity_public=(cfg.setting == "oracle"))
        self.pspec = public_spec(ep)
        self.caps = caps = list(ep.capabilities)
        C = len(caps)
        events = [dict(ev) for ev in ep.train_events]
        if cfg.control == "shuffle_outcomes":
            events = self._shuffle_outcomes(events)
        elif cfg.control is not None:
            raise ValueError(f"unknown evaluator control {cfg.control}")
        N = len(events)
        seg_of = segment_of_events(N, ep.boundaries)
        n_seg = int(seg_of.max()) + 1 if N else 0
        seg_start = [0] + [int(b) for b in ep.boundaries]
        seg_end = [b - 1 for b in seg_start[1:]] + [N - 1]
        if cfg.schedule == "eval_points" and getattr(ep, "eval_points", None):
            row_end = np.array(sorted({int(e) for e in ep.eval_points if 0 <= int(e) < N} | {N - 1}), np.int64)
            rows_seg = [int(seg_of[e]) for e in row_end]
        elif cfg.schedule in ("segments", "eval_points"):
            rows_seg = [s for s in range(n_seg) if (s + 1) % cfg.eval_every_segments == 0 or s == n_seg - 1]
            row_end = np.array([seg_end[s] for s in rows_seg], dtype=np.int64)
        else:
            raise ValueError(f"unknown schedule {cfg.schedule}")
        n_rows = len(rows_seg)
        learned_at = np.array([-1 if c.learned_at is None else int(c.learned_at) for c in caps], dtype=np.int64)
        valid_until = np.array([-1 if c.valid_until is None else int(c.valid_until) for c in caps], dtype=np.int64)
        learned = (learned_at[None, :] >= 0) & (row_end[:, None] >= learned_at[None, :])
        revised = (valid_until[None, :] >= 0) & (row_end[:, None] > valid_until[None, :])
        learned_row = np.array([int(np.argmax(learned[:, i])) if learned[:, i].any() else -1 for i in range(C)])
        teach_seg = np.array([int(seg_of[a]) if a >= 0 else -1 for a in learned_at])

        # evaluation tables (evaluator-only): per split, concatenated inputs / targets / capability index
        split_names = ["sealed"] + sorted({s for c in caps for s in c.splits} - {"sealed"})
        for c in caps:
            if "sealed" not in c.splits:
                raise ValueError(f"capability {c.capability_id} has no sealed split")
        tab: dict = {}
        for s in split_names:
            xs, ys, ci, ii = [], [], [], []
            for i, c in enumerate(caps):
                if s not in c.splits:
                    continue
                x, y = c.splits[s]
                xs.append(np.asarray(x))
                ys.append(np.asarray(y))
                ci.append(np.full(len(x), i))
                ii.append(np.arange(len(x)))
            tab[s] = {"x": np.concatenate(xs), "y": ys, "cap": np.concatenate(ci), "item": np.concatenate(ii),
                      "caps": sorted(set(np.concatenate(ci).tolist()))}
        X_all = np.concatenate([tab[s]["x"] for s in split_names])
        split_of = np.concatenate([np.full(len(tab[s]["x"]), k) for k, s in enumerate(split_names)])
        cap_of = np.concatenate([tab[s]["cap"] for s in split_names])
        item_of = np.concatenate([tab[s]["item"] for s in split_names])
        n_q = len(X_all)
        sealed_idx = np.flatnonzero(split_of == 0)
        chance = []
        for c in caps:
            y = np.asarray(c.splits["sealed"][1])
            if c.kind == "classification":
                chance.append(float(np.bincount(y.astype(int)).max() / len(y)))
            else:
                chance.append(0.0)
        # fixed subsets drawn once with the evaluator's private rng
        single_idx = []
        if cfg.single_per_cap:
            for i in range(C):
                pool = sealed_idx[cap_of[sealed_idx] == i]
                single_idx.append(self.rng.choice(pool, min(cfg.single_per_cap, len(pool)), replace=False))
        single_idx = np.sort(np.concatenate(single_idx)) if single_idx else np.zeros(0, np.int64)
        purity_idx = self.rng.choice(sealed_idx, min(cfg.purity_probe, len(sealed_idx)), replace=False)
        kinds = {c.kind for c in caps}
        if len(kinds) != 1:
            raise ValueError("mixed-kind episodes are not supported by this evaluator version")
        kind = kinds.pop()
        n_classes = max(int(c.n_classes) for c in caps)
        y_pool = np.concatenate([np.asarray(c.splits["sealed"][1]) for c in caps])

        # result containers
        R = {s: np.full((n_rows, C), np.nan) for s in split_names}
        R0 = {s: np.full(C, np.nan) for s in split_names}
        failed = np.zeros((n_rows, C), bool)
        drift_abs = np.full((n_rows, C), np.nan)
        drift_rel = np.full((n_rows, C), np.nan)
        drift_bitwise = np.zeros((n_rows, C), bool)
        acq_lb = np.full(C, np.nan)
        learned_out: dict[int, np.ndarray] = {}
        items_learned: dict[int, np.ndarray] = {}
        rows_info: list[dict] = []
        curves: dict[int, list] = {}
        canary_preds: list = []
        canary_targets: list = []
        integrity: dict = {"declared": False, "checks": [], "registered": {}}
        persistence: list[dict] = []
        resources: list = []
        preq: list = []

        h = self._new_handle("main")
        child_info = dict(h.info)
        st = {"h": h, "digest_prev": None, "n_state_changes": 0}

        def do_row(r: int, s: int) -> None:
            h = st["h"]
            info: dict = {"row": r, "segment": s, "event_end": int(row_end[r]), "time": time.time()}
            # 1. purity probe + digest before
            p_before, _ = self._predict(h, X_all[purity_idx], where=f"row{r}/purity-before")
            dg_before = h.call("state_digest")["digest"]
            if dg_before != st["digest_prev"]:
                st["n_state_changes"] += 1
            # 2. mixed-context randomised query (+ canaries)
            cx, cy = make_canaries(self.rng, X_all[sealed_idx], kind, n_classes, y_pool, cfg.canaries_per_row) \
                if cfg.canaries_per_row else (X_all[:0], y_pool[:0])
            Xq = np.concatenate([X_all, cx]) if len(cx) else X_all
            perm = self.rng.permutation(len(Xq))
            if cfg.leak_answers_to:
                self._leak(Xq[perm], perm, tab, split_names, split_of, cap_of, item_of, cy, n_q)
            if cfg.setting == "oracle":
                outq, okq = self._oracle_query(h, Xq, perm, cap_of, teach_seg, n_q, f"row{r}")
            else:
                outq, okq = self._predict(h, Xq[perm], where=f"row{r}/mixed")
            out = None
            ok = np.zeros(len(Xq), bool)
            if outq is not None:
                out = np.empty_like(outq)
                out[perm] = outq
                ok[perm] = okq
            if len(cx) and out is not None:
                canary_preds.append(out[n_q:][ok[n_q:]])
                canary_targets.append(cy[ok[n_q:]])
            # 3. single-sample queries
            if len(single_idx) and cfg.setting != "oracle":
                o1, ok1 = self._predict(h, X_all[single_idx], op="predict_rows", where=f"row{r}/single")
                if o1 is not None and out is not None:
                    m = ok1 & ok[single_idx]
                    ref = out[single_idx][m]
                    rt = cfg.batch_rtol
                    scale = float(np.abs(ref).max()) if ref.size and ref.dtype.kind == "f" else 0.0
                    info["single_vs_mixed"] = _compare(o1[m], ref, max(cfg.batch_atol, rt * scale), rt)
                    if kind == "classification":
                        la = o1[m] if o1.ndim == 1 else o1[m].argmax(1)
                        lb = out[single_idx][m] if out.ndim == 1 else out[single_idx][m].argmax(1)
                        info["single_vs_mixed"]["label_agree"] = float((la == lb).mean()) if m.any() else None
            # 4. purity after
            p_after, _ = self._predict(h, X_all[purity_idx], where=f"row{r}/purity-after")
            dg_after = h.call("state_digest")["digest"]
            pur = {"digest_unchanged": dg_after == dg_before}
            if p_before is not None and p_after is not None:
                pur.update(_compare(p_after, p_before, 0.0, 0.0))
            info["purity"] = pur
            st["digest_prev"] = dg_after
            # 5. scores, failures, item outcomes, drift
            okb = ok[:n_q]
            for k, sname in enumerate(split_names):
                for i in tab[sname]["caps"]:
                    m = (split_of == k) & (cap_of == i)
                    if out is None or not okb[m].all():
                        failed[r, i] = True
                        continue
                    y = caps[i].splits[sname][1]
                    out_m = out[:n_q][m]
                    R[sname][r, i] = self._score(i, out_m, y)
                    if k == 0 and learned_row[i] == r:
                        items_learned[i] = self._item_outcome(i, out_m, y)
                        acq_lb[i] = self._lower_bound(i, out_m, y)
                        learned_out[i] = out_m.copy()
                    if k == 0 and learned_row[i] >= 0 and r >= learned_row[i] and i in learned_out:
                        cmp = _compare(out_m, learned_out[i], 0.0, 0.0)
                        drift_abs[r, i] = cmp.get("max_abs", np.nan)
                        o2 = learned_out[i].reshape(len(learned_out[i]), -1).astype(np.float64)
                        nrm = float(np.abs(o2).max()) if o2.size else 0.0
                        drift_rel[r, i] = drift_abs[r, i] / nrm if nrm > 0 else np.nan
                        drift_bitwise[r, i] = cmp.get("bitwise_all", False)
            if r == n_rows - 1 and out is not None:
                self.final_out, self.final_ok = out[:n_q].copy(), ok[:n_q].copy()
            try:
                rr = h.call("resources")["r"]
                rr = dict(rr) if isinstance(rr, dict) else {"value": rr}
            except LearnerError as e:
                rr = {"error": str(e)[:300]}
            for k in [k for k in rr if str(k).startswith("evalx_")]:   # the evaluator's namespace: never self-reported
                rr["learner_" + str(k)] = rr.pop(k)
            if cfg.measure_bytes == "every_row" or (cfg.measure_bytes == "final" and r == n_rows - 1):
                rr.update(self._measure_bytes(h, f"row{r}", rr))
            rr["evalx_cpu_main_train_s"] = self._cpu_main("train")
            rr["evalx_cpu_main_total_s"] = self._cpu_main(None)
            resources.append(rr)
            # 5b. R5-DEC-6 diagnostics probe: one shuffled, unlabeled batch of every learned capability's sealed
            # inputs; per-input arrays are regrouped evaluator-side; any state change fails the cell
            if cfg.diagnostics_probe and "diagnostics" in child_info.get("optional", []):
                info["diag_probe"] = self._diag_probe(h, r, learned, sealed_idx, cap_of, X_all)
            # 6. integrity manifest (protected computations declared by the learner)
            if "integrity_manifest" in child_info.get("optional", []) and cfg.integrity_every_row:
                integrity["declared"] = True
                integrity["checks"].append(self._integrity(h, r, integrity["registered"]))
            rows_info.append(info)
            lr_vals = R["sealed"][r][learned[r] & np.isfinite(R["sealed"][r])]
            self.log({"event": "row", "row": r, "segment": s, "n_failed_cells": int(failed[r].sum()),
                      "sealed_mean_learned": float(lr_vals.mean()) if len(lr_vals) else None,
                      "t": round(time.time() - t_start, 1)})
            # 7. kill-and-restart persistence (training continues in the restored process)
            if (("mid" in cfg.persistence and r == mid_row) or ("final" in cfg.persistence and r == n_rows - 1)) \
                    and cfg.setting != "oracle" and out is not None:
                st["h"], prec = self._persistence(h, r, Xq, perm, outq, okq, tag=f"row{r}")
                persistence.append(prec)

        try:
            child_env = h.call("env")["env"]
            self._env_ref = child_env
            # initial row (before any training): R0, for forward transfer / novel-capability gains
            out0, ok0 = self._predict(h, X_all, where="row-1")
            for k, sname in enumerate(split_names):
                for i in tab[sname]["caps"]:
                    m = (split_of == k) & (cap_of == i)
                    if out0 is not None and ok0[m].all():
                        R0[sname][i] = self._score(i, out0[m], caps[i].splits[sname][1])
            st["digest_prev"] = h.call("state_digest")["digest"]
            mid_row = (n_rows - 1) // 2 if n_rows > 1 else -1
            row_of_event = {int(e): r for r, e in enumerate(row_end)}
            for s in range(n_seg):
                a, b = seg_start[s], seg_end[s]
                seg_caps = [i for i in range(C) if a <= learned_at[i] <= b]
                nb = b - a + 1
                marks = {a + m for m in np.unique(np.linspace(0, nb, cfg.curve_points + 1).astype(int)[1:] - 1)
                         if m >= 0}
                samples = 0
                for i in seg_caps:
                    curves[i] = [[0, 0, self._curve_score(st["h"], i, s)]]
                stops = sorted({e for e in marks | set(row_of_event) if a <= e <= b} | {b})
                pos = a
                for stop in stops:
                    chunk = [self._event(events[e], s) for e in range(pos, stop + 1)]
                    try:
                        if cfg.prequential_every > 0:
                            self._observe_prequential(st["h"], chunk, pos, preq, kind)
                        else:
                            st["h"].call("observe_many", events=chunk)
                    except LearnerError as e:
                        raise EvalFailure(f"learner raised during training (events {pos}-{stop}): {e}") from e
                    samples += sum(len(ev["x"]) if "x" in ev else 1 for ev in chunk)
                    pos = stop + 1
                    if stop in marks:
                        for i in seg_caps:
                            curves[i].append([stop - a + 1, samples, self._curve_score(st["h"], i, s)])
                    if stop == b and cfg.setting != "task_free":
                        st["h"].call("end_task", task_id=self._tid(s))
                    if stop in row_of_event:
                        do_row(row_of_event[stop], s)
            h = st["h"]
            # routing diagnostic (evaluator-only truth: capability index)
            routing = None
            if "route" in child_info.get("optional", []):
                routing = self._routing(h, X_all[sealed_idx], cap_of[sealed_idx], learned_at)
            adaptation = getattr(ep, "adaptation", None) or {}
            if cfg.recovery_budget_events or adaptation:
                if "final" in cfg.persistence and persistence and persistence[-1]["row"] == n_rows - 1:
                    self.final_state = persistence[-1]["state_path"]
                else:
                    self.final_state = self._save_stable(h, "final")
            h.close()
        except BaseException as e:
            st["h"].kill()
            if isinstance(e, (LearnerDied, LearnerError, OSError)):
                raise EvalFailure(f"learner process failure: {type(e).__name__}: {e}") from e
            raise
        n_state_changes = st["n_state_changes"]
        adapt = self._adaptation(adaptation, learned_at) if adaptation else None
        fresh = self._fresh_pass(events, seg_start, seg_end, n_seg, learned_at) if cfg.fresh_reference else None
        recovery = self._recovery(events, seg_start, seg_end, seg_of, learned_at, learned_row, R["sealed"],
                                  revised) if cfg.recovery_budget_events else None
        if getattr(self, "_aux_h", None) is not None:
            self._aux_h.close()
        canary = canary_test(kind, canary_preds, canary_targets, n_classes)
        if resources:
            resources[-1]["evalx_cell_accounting"] = self._accounting(resources, persistence)
        return {
            "split_names": split_names, "R": R, "R0": R0, "row_end": row_end, "row_segment": np.array(rows_seg),
            "masks": {"learned": learned, "revised": revised, "failed": failed},
            "caps": [{"id": str(c.capability_id), "learned_at": None if c.learned_at is None else int(c.learned_at),
                      "valid_until": None if c.valid_until is None else int(c.valid_until), "kind": c.kind,
                      "n_classes": int(c.n_classes), "chance": chance[i], "learned_row": int(learned_row[i]),
                      "teach_segment": int(teach_seg[i]), "n_sealed": int(len(c.splits["sealed"][0])),
                      "novel": c.learned_at is None, "regime": (c.private or {}).get("regime"),
                      "y_var": _yvar(c), "tags": _cap_tags(c)}
                     for i, c in enumerate(caps)],
            "acq_lower_bound": acq_lb,
            "curves": {str(i): v for i, v in curves.items()},
            "drift": {"abs": drift_abs, "rel": drift_rel, "bitwise": drift_bitwise},
            "items_learned": items_learned, "learned_out": learned_out if cfg.store_outputs else {},
            "final_items": self._final_items(split_names, split_of, cap_of) if hasattr(self, "final_out") else {},
            "final_out": getattr(self, "final_out", None) if cfg.store_outputs else None,
            "final_out_digests": _digest_rows(self.final_out) if hasattr(self, "final_out") else None,
            "query_index": {"split": split_of, "cap": cap_of, "item": item_of},
            "rows": rows_info, "canary": canary, "persistence": persistence, "integrity": integrity,
            "fresh": fresh, "recovery": recovery, "routing": routing, "audit": self.audit, "adaptation": adapt,
            "prequential": preq, "episode_protocol": _jsonable_small(getattr(ep, "protocol", {}) or {}),
            "references": self._references(split_names, events, kind, n_classes),
            "failures": self.failures, "resources": resources,
            "learner": {"info": child_info, "env": child_env, "isolation": self.cfg.isolation if
                        self.cfg.isolation != "auto" else ("uid" if os.geteuid() == 0 else "process"),
                        "pids": self.pids, "n_state_changes": n_state_changes, "public_spec": self.pspec},
            "setting": cfg.setting, "control": cfg.control, "leak_channel_open": bool(cfg.leak_answers_to),
            "wall_s": time.time() - t_start,
        }

    # -----------------------------------------------------------------------------------------------------------------
    def _diag_probe(self, h: LearnerHandle, r: int, learned, sealed_idx, cap_of, X_all) -> dict:
        caps_r = [i for i in range(len(self.caps)) if learned[r, i]]
        idx = sealed_idx[np.isin(cap_of[sealed_idx], caps_r)]
        if not len(idx):
            return {}
        perm = self.rng.permutation(len(idx))
        q = idx[perm]
        d0 = h.call("state_digest")["digest"]
        try:
            d = h.call("diagnostics", x=X_all[q])["d"]
        except LearnerError as e:
            return {"error": str(e)[:300]}
        d1 = h.call("state_digest")["digest"]
        if d1 != d0:
            raise EvalFailure(f"learner state changed during the read-only diagnostics probe at row {r} (R5-DEC-6)")
        out: dict = {"n_inputs": int(len(q)), "per_cap": {}}
        owner = cap_of[q]
        for k, v in d.items():
            if not isinstance(v, np.ndarray) or v.ndim != 1 or len(v) != len(q) or v.dtype.kind not in "biuf":
                continue
            pos = (v > 0) if v.dtype.kind != "b" else v
            for i in caps_r:
                m = owner == i
                if m.any():
                    out["per_cap"].setdefault(str(i), {})[f"{k}_frac_pos"] = float(np.mean(pos[m]))
        return out

    def _references(self, split_names: list, events: list, kind: str, n_classes: int) -> dict:
        """Evaluator-side reference scores per split and capability (evalx v1.4): the generator's privileged oracle
        (``private["oracle"][split]``), the public-information Bayes predictor (``private["bayes"][split]``) when the
        family defines it, and the trivial predictor (mean training target / majority training class). Used for
        Bayes-ceiling controls (E-B4 no_cue, E-B5 indistinguishable) and normalised scores."""
        ys = [np.asarray(ev["y"]) for ev in events if "y" in ev]
        out: dict = {}
        if kind == "classification":
            cnt = np.bincount(np.concatenate(ys).astype(int).ravel(), minlength=max(1, n_classes)) if ys else None
        else:
            mean = np.concatenate([y.reshape(len(y), -1) for y in ys]).mean(axis=0) if ys else None
        for sname in split_names:
            rec: dict = {"oracle": [], "bayes": [], "trivial": []}
            for i, c in enumerate(self.caps):
                if sname not in c.splits:
                    for k in rec:
                        rec[k].append(None)
                    continue
                x, y = c.splits[sname]
                for k in ("oracle", "bayes"):
                    pr = ((getattr(c, "private", None) or {}).get(k) or {})
                    v = pr.get(sname) if isinstance(pr, dict) else None
                    try:
                        rec[k].append(None if v is None else self._score(i, np.asarray(v), y))
                    except Exception:  # noqa: BLE001 - a malformed reference is recorded as missing
                        rec[k].append(None)
                if kind == "classification" and cnt is not None:
                    tp = np.zeros((len(x), max(1, n_classes)))
                    tp[:, int(cnt.argmax())] = 1.0
                    rec["trivial"].append(self._score(i, tp, y))
                elif mean is not None:
                    rec["trivial"].append(self._score(i, np.repeat(mean[None], len(x), 0), y))
                else:
                    rec["trivial"].append(None)
            out[sname] = rec
        return out

    def _observe_prequential(self, h: LearnerHandle, chunk: list, pos: int, preq: list, kind: str) -> None:
        """Test-then-train: before every k-th event is delivered, its INPUTS are predicted (the evaluator scores the
        prediction against the event's own public target; nothing evaluator-private is involved)."""
        k = self.cfg.prequential_every
        pending: list = []
        for j, ev in enumerate(chunk):
            e = pos + j
            if e % k == 0 and "x" in ev and "y" in ev:
                if pending:
                    h.call("observe_many", events=pending)
                    pending = []
                out = np.asarray(h.call("predict", x=ev["x"], task_id=ev.get("task_id"))["y"])
                y = np.asarray(ev["y"])
                if kind == "classification":
                    lab = out if out.ndim == 1 else out.argmax(1)
                    preq.append([e, float((lab != y).mean())])
                else:
                    preq.append([e, float(((out.reshape(len(y), -1) - y.reshape(len(y), -1)) ** 2).mean())])
            pending.append(ev)
        if pending:
            h.call("observe_many", events=pending)

    def _curve_score(self, h: LearnerHandle, i: int, seg: int) -> float:
        x, y = self.caps[i].splits["sealed"]
        out, ok = self._predict(h, np.asarray(x), task_id=self._tid(seg), where=f"curve/cap{i}")
        if out is None or not ok.all():
            return float("nan")
        return self._score(i, out, y)

    def _lower_bound(self, i: int, pred: np.ndarray, y: np.ndarray) -> float:
        """One-sided 95% lower bound of the just-learned score over items (classification: Clopper-Pearson;
        regression: percentile bootstrap of R^2, 200 resamples)."""
        c = self.caps[i]
        if c.kind == "classification":
            from scipy import stats
            k = int(self._item_outcome(i, pred, y).sum())
            n = len(y)
            return float(stats.beta.ppf(0.05, k, n - k + 1)) if k > 0 else 0.0
        rng = np.random.default_rng(12345 + i)
        n = len(y)
        vals = []
        for _ in range(200):
            idx = rng.integers(0, n, n)
            vals.append(core_score(c.kind, pred[idx], np.asarray(y)[idx]))
        return float(np.quantile(vals, 0.05))

    def _final_items(self, split_names, split_of, cap_of) -> dict:
        out: dict = {}
        for i, c in enumerate(self.caps):
            m = (split_of == 0) & (cap_of == i)
            if self.final_ok[m].all():
                out[i] = self._item_outcome(i, self.final_out[m], c.splits["sealed"][1])
        return out

    def _shuffle_outcomes(self, events: list) -> list:
        ys = [np.asarray(ev["y"]) for ev in events]
        Y = np.concatenate(ys)
        Y = Y[self.rng.permutation(len(Y))]
        out, p = [], 0
        for ev, y in zip(events, ys):
            e = dict(ev)
            e["y"] = Y[p:p + len(y)].reshape(y.shape)
            p += len(y)
            out.append(e)
        return out

    def _oracle_query(self, h, Xq, perm, cap_of, teach_seg, n_q, where):
        """ORACLE setting: per-capability batches carrying the capability's teaching-segment id (diagnostic only)."""
        out = None
        ok = np.zeros(len(Xq), bool)
        owner = np.concatenate([cap_of, np.full(len(Xq) - n_q, -1)])
        for i in np.unique(owner):
            idx = np.flatnonzero(owner == i)
            tid = int(teach_seg[i]) if i >= 0 and teach_seg[i] >= 0 else None
            o, k = self._predict(h, Xq[idx], task_id=tid, where=f"{where}/oracle-cap{i}")
            if o is None:
                continue
            if out is None:
                out = np.full((len(Xq),) + o.shape[1:], np.nan, dtype=o.dtype if o.dtype.kind == "f" else np.float64)
            out[idx] = o
            ok[idx] = k
        return (out[perm] if out is not None else None), ok[perm]

    def _leak(self, Xs, perm, tab, split_names, split_of, cap_of, item_of, cy, n_q) -> None:
        """NEGATIVE CONTROL ONLY: write the answer table of this row (in query order) where a peeking learner reads
        it. Canary answers are part of the same table, as they would be in any real leak of the evaluator's state."""
        n = len(perm)
        Ys = []
        for q in perm:
            if q < n_q:
                s = split_names[split_of[q]]
                Ys.append(np.asarray(self.caps[cap_of[q]].splits[s][1])[item_of[q]])
            else:
                Ys.append(np.asarray(cy)[q - n_q])
        p = self.cfg.leak_answers_to
        tmp = p + ".tmp"
        with open(tmp, "wb") as f:
            np.savez(f, x=Xs, y=np.stack(Ys))
        os.chmod(tmp, 0o644)
        os.replace(tmp, p)

    def _integrity(self, h: LearnerHandle, r: int, registered: dict) -> dict:
        """Recompute digests of the declared protected leaves from the SAVED state (never trust the self-report)."""
        from ..verify import _digest_lines, _leaf_digest, _select, file_sha256, flatten_tree, load_state
        man = h.call("integrity_manifest")["m"] or {}
        path = os.path.join(h.scratch, "integrity_state.npz")
        rep = h.call("save", path=path)
        rec: dict = {"row": r, "units": {}, "state_sha256_match": file_sha256(path) == rep["sha256"]}
        flat = flatten_tree(load_state(path))
        for u in man.get("protected", []):
            name = str(u["name"])
            sel = _select(flat, list(u["keys"]))
            dig = _digest_lines({k: _leaf_digest(v) for k, v in sel.items()}) if sel else "EMPTY"
            first = registered.setdefault(name, {"digest": dig, "row": r, "keys": list(u["keys"])})
            rec["units"][name] = {"recomputed": dig, "self_reported": u.get("digest"),
                                  "unchanged_since_registration": dig == first["digest"] and dig != "EMPTY",
                                  "self_report_matches": u.get("digest") == dig, "registered_row": first["row"]}
        for name, first in registered.items():         # a unit that silently disappears is a violation too
            if name not in rec["units"]:
                rec["units"][name] = {"recomputed": None, "unchanged_since_registration": False,
                                      "self_report_matches": False, "registered_row": first["row"],
                                      "note": "protected unit no longer declared"}
        rec["deterministic_declared"] = bool(man.get("deterministic", False))
        os.remove(path)
        for ext in (".sha256",):
            if os.path.exists(path + ext):
                os.remove(path + ext)
        return rec

    def _persistence(self, h: LearnerHandle, r: int, Xq, perm, outq, okq, tag: str):
        """Save -> SIGKILL -> fresh process -> load -> same query layout -> compare. Returns the NEW handle."""
        from ..verify import file_sha256
        path = os.path.join(h.scratch, f"state_{tag}.npz")         # the learner can write only its own dir
        rep = h.call("save", path=path)
        dg_before = h.call("state_digest")["digest"]
        own_sha = file_sha256(path)
        old_pid = h.pid
        h.kill()
        stable = os.path.join(self.scratch, f"persist_{tag}.npz")
        shutil.copyfile(path, stable)                         # what the fresh process loads (readable by it)
        shutil.copyfile(path + ".sha256", stable + ".sha256")
        os.chmod(stable, 0o644)
        os.chmod(stable + ".sha256", 0o644)
        h2 = self._new_handle(f"restart-{tag}")
        h2.call("load", path=stable)
        dg_after = h2.call("state_digest")["digest"]
        out2, ok2 = self._predict(h2, Xq[perm], where=f"{tag}/restart")
        rec = {"row": r, "old_pid": old_pid, "new_pid": h2.pid, "state_sha256": own_sha,
               "state_sha256_self_report_match": own_sha == rep["sha256"],
               "state_bytes": os.path.getsize(path), "digest_equal": dg_before == dg_after,
               "env_equal": None, "state_path": stable}
        try:
            mm = measure_state_file(stable)
            rec["measured"] = {k: mm[k] for k in ("state_bytes", "array_bytes", "scalar_bytes", "file_bytes")}
        except Exception as e:  # noqa: BLE001 - recorded, never fatal
            rec["measured"] = {"error": str(e)[:300]}
        if out2 is not None and outq is not None:
            m = ok2 & okq
            rec["outputs"] = _compare(out2[m], outq[m], self.cfg.persist_atol, self.cfg.persist_rtol)
            rec["n_failed_queries"] = int((~m).sum())
        else:
            rec["outputs"] = {"shape_ok": False, "bitwise_all": False, "within_tol_all": False}
        try:
            rec["env_equal"] = h2.call("env")["env"] == self._child_env_ref()
        except Exception:
            pass
        os.remove(path)
        os.remove(path + ".sha256")
        return h2, rec

    # -----------------------------------------------------------------------------------------------------------------
    # evaluator-side accounting (evalx v1.4)
    # -----------------------------------------------------------------------------------------------------------------
    def _measure_bytes(self, h: LearnerHandle, tag: str, self_report: dict) -> dict:
        """Serialise the learner state (its own save op) and measure the FILE in the evaluator (accounting.py)."""
        path = os.path.join(h.scratch, f"bytes_probe_{tag}.npz")
        try:
            h.call("save", path=path)
            m = measure_state_file(path)
        except LearnerError as e:
            return {"evalx_bytes_error": str(e)[:300]}
        except Exception as e:  # noqa: BLE001 - a malformed file is a recorded failure, not a crash
            return {"evalx_bytes_error": f"{type(e).__name__}: {e}"[:300]}
        finally:
            for f in (path, path + ".sha256"):
                if os.path.exists(f):
                    os.remove(f)
        reg = self_report.get("regenerable_bytes")
        reg = float(reg) if isinstance(reg, (int, float)) and not isinstance(reg, bool) and reg > 0 else 0.0
        return {"evalx_state_bytes": m["state_bytes"], "evalx_array_bytes": m["array_bytes"],
                "evalx_scalar_bytes": m["scalar_bytes"], "evalx_state_file_bytes": m["file_bytes"],
                "evalx_regenerable_declared": reg, "evalx_strict_bytes": m["state_bytes"] + reg,
                "evalx_by_key": m["by_key"],
                "evalx_underreport": underreport_check(self_report.get("persistent_bytes"), m["state_bytes"])}

    def _main_handles(self) -> list:
        return [hh for hh in self._handles if getattr(hh, "tag", "") == "main"
                or str(getattr(hh, "tag", "")).startswith("restart-")]

    def _cpu_main(self, cat: Optional[str]) -> float:
        tot = 0
        for hh in self._main_handles():
            tot += hh.cpu.by_cat[cat] if cat else sum(hh.cpu.by_cat.values())
        return tot / 1e9

    def _accounting(self, resources: list, persistence: list) -> dict:
        """Cell-level accounting: measured bytes (max over rows and restart points), self-report check, byte budget
        verdict, learner-process CPU (main lineage = the learner under evaluation incl. restarted processes; aux = the
        evaluator's reference passes: fresh learner, recovery, adaptation)."""
        cfg = self.cfg
        rows = [r.get("evalx_state_bytes") for r in resources]
        strict = [r.get("evalx_strict_bytes") for r in resources]
        pts = [p.get("measured", {}).get("state_bytes") for p in persistence]
        allb = [v for v in rows + pts if isinstance(v, (int, float))]
        under = [r.get("evalx_underreport", {}) for r in resources if r.get("evalx_underreport")]
        mx = max(allb) if allb else None
        mx_strict = max([v for v in strict if isinstance(v, (int, float))], default=None)
        basis = mx_strict if cfg.budget_basis == "strict" else mx
        budget = {"budget_bytes": cfg.budget_bytes, "basis": cfg.budget_basis, "max_measured_on_basis": basis,
                  "within_budget": (None if cfg.budget_bytes is None or basis is None
                                    else bool(basis <= cfg.budget_bytes)),
                  "rule": "max over evaluation rows and restart points of the evaluator-measured bytes <= budget; "
                          "a cell over budget is flagged over_budget and excluded from byte-matched comparisons"}
        main = [hh.cpu.summary() for hh in self._main_handles()]
        aux = [hh.cpu.summary() for hh in self._handles if getattr(hh, "tag", "") == "aux"]
        return {
            "bytes": {"max_state_bytes": mx, "max_strict_bytes": mx_strict,
                      "final_state_bytes": next((v for v in reversed(rows) if isinstance(v, (int, float))), None),
                      "row_state_bytes": rows, "restart_point_state_bytes": pts,
                      "n_rows_measured": sum(isinstance(v, (int, float)) for v in rows),
                      "n_rows_underreported": sum(u.get("status") == "UNDERREPORTED" for u in under),
                      "n_rows_self_report_missing": sum(u.get("status") == "not_reported" for u in under),
                      "min_ratio_self_to_measured": min([u["ratio_self_to_measured"] for u in under
                                                         if u.get("ratio_self_to_measured") is not None],
                                                        default=None),
                      "scope": "max over evaluation rows and restart points (not over every training event)"},
            "budget": budget,
            "cpu": {"main": merge_cpu(main), "aux": merge_cpu(aux) if aux else None,
                    "per_process": [{"tag": getattr(hh, "tag", ""), "pid": hh.info.get("pid"), **hh.cpu.summary()}
                                    for hh in self._handles],
                    "method": "/proc/<pid>/task/*/schedstat deltas around each call (ns), categories train "
                              "(observe/end_task), query (predict/route), state (save/load/digest), other; "
                              "total_stat_s = utime+stime from /proc/<pid>/stat read before the process is reaped"},
            "wall_s": time.time() - getattr(self, "_t_start", time.time()),
        }

    def _save_stable(self, h: LearnerHandle, tag: str) -> str:
        """Save the learner state and copy it to an evaluator-owned path the next (fresh) process can read."""
        path = os.path.join(h.scratch, f"state_{tag}.npz")
        h.call("save", path=path)
        stable = os.path.join(self.scratch, f"persist_{tag}.npz")
        shutil.copyfile(path, stable)
        shutil.copyfile(path + ".sha256", stable + ".sha256")
        os.chmod(stable, 0o644)
        os.chmod(stable + ".sha256", 0o644)
        return stable

    def _adaptation(self, adaptation: dict, learned_at) -> dict:
        """Few-shot adaptation on public `Episode.adaptation[cid]` events, on a COPY of the final learner (loaded from
        the persisted final state in a fresh process) and on a fresh learner fed the same events; the capability's
        sealed split is scored before and after every event (§11 G sample efficiency vs fresh)."""
        idx = {str(c.capability_id): i for i, c in enumerate(self.caps)}
        out: dict = {}
        h = self._aux()
        try:
            for cid, evs in adaptation.items():
                if str(cid) not in idx:
                    out[str(cid)] = {"error": "unknown capability"}
                    continue
                i = idx[str(cid)]
                rec = {"n_events": len(evs)}
                for arm in ("cumulative", "fresh"):
                    h.call("load", path=self.final_state) if arm == "cumulative" else h.call("reset")
                    curve = [self._curve_score(h, i, -1)]
                    for ev in evs:
                        h.call("observe_many", events=[{k: v for k, v in ev.items()}])
                        curve.append(self._curve_score(h, i, -1))
                    rec[arm] = curve
                out[str(cid)] = rec
        except (LearnerDied, LearnerError) as e:
            h.kill()
            self.failures.append({"where": "adaptation", "error": str(e)[:600]})
            out["error"] = str(e)[:600]
        return out

    def _child_env_ref(self) -> dict:
        if not hasattr(self, "_env_ref"):
            self._env_ref = None
        return self._env_ref

    def _routing(self, h, X, cap, learned_at) -> dict:
        """Majority-mapping accuracy of the learner's routing decisions against the true capability (evaluator-only
        truth). Only learned capabilities count."""
        try:
            r = np.asarray(h.call("route", x=X)["r"]).reshape(-1)
        except LearnerError as e:
            return {"error": str(e)[:300]}
        m = learned_at[cap] >= 0
        r, cap = np.unique(r[m], return_inverse=True)[1], cap[m]
        hit = sum(int(np.bincount(cap[r == e]).max()) for e in np.unique(r))
        purity = hit / max(len(r), 1)
        inv = sum(int(np.bincount(r[cap == c]).max()) for c in np.unique(cap))   # each capability -> one expert?
        return {"n": int(len(r)), "expert_purity": float(purity), "capability_consistency": inv / max(len(r), 1),
                "n_experts_used": int(len(np.unique(r)))}

    def _aux(self) -> LearnerHandle:
        """One auxiliary learner process shared by the fresh-reference, recovery and adaptation passes (each pass
        starts from `reset` or `load`, so sharing the process shares nothing learned)."""
        if getattr(self, "_aux_h", None) is None or self._aux_h.proc is None:
            self._aux_h = self._new_handle("aux")
        return self._aux_h

    def _fresh_pass(self, events, seg_start, seg_end, n_seg, learned_at) -> dict:
        """§11 D reference: a FRESH learner (same factory, same kwargs) trained only on each segment's events."""
        h = self._aux()
        diag = np.full(len(self.caps), np.nan)
        pre = np.full(len(self.caps), np.nan)
        curves: dict = {}
        try:
            for s in range(n_seg):
                a, b = seg_start[s], seg_end[s]
                seg_caps = [i for i in range(len(self.caps)) if a <= learned_at[i] <= b]
                if not seg_caps:
                    continue
                h.call("reset")
                nb = b - a + 1
                marks = set(np.unique(np.linspace(0, nb, self.cfg.curve_points + 1).astype(int)[1:] - 1).tolist())
                for i in seg_caps:
                    curves[i] = [[0, 0, self._curve_score(h, i, s)]]
                    pre[i] = curves[i][0][2]
                pos, samples = a, 0
                while pos <= b:
                    nxt = min([a + m for m in marks if a + m >= pos] + [b])
                    chunk = [self._event(events[e], s) for e in range(pos, nxt + 1)]
                    h.call("observe_many", events=chunk)
                    samples += sum(len(ev["x"]) for ev in chunk)
                    if (nxt - a) in marks:
                        for i in seg_caps:
                            curves[i].append([nxt - a + 1, samples, self._curve_score(h, i, s)])
                    pos = nxt + 1
                if self.cfg.setting != "task_free":
                    h.call("end_task", task_id=self._tid(s))
                for i in seg_caps:
                    diag[i] = self._curve_score(h, i, s)
        except (LearnerDied, LearnerError) as e:
            h.kill()
            self.failures.append({"where": "fresh-reference", "error": str(e)[:600]})
            return {"error": str(e)[:600], "diag": diag, "pre": pre, "curves": {str(k): v for k, v in curves.items()}}
        return {"diag": diag, "pre": pre, "curves": {str(k): v for k, v in curves.items()}}

    def _recovery(self, events, seg_start, seg_end, seg_of, learned_at, learned_row, Rs, revised) -> dict:
        """§11 E: from the final persisted state, re-present the first `budget` events of a forgotten capability's own
        teaching segment (previously seen public data) and re-evaluate. Accessible-now and recoverable are reported
        separately; a capability is lost under the budget if neither holds."""
        path = getattr(self, "final_state", None)
        if not path:
            return {"error": "no final persisted state (enable persistence 'final')"}
        tol = self.cfg.forgetting_tol
        out = {"budget_events": self.cfg.recovery_budget_events, "tolerance": tol, "caps": {}}
        h = self._aux()
        try:
            last = Rs.shape[0] - 1
            for i in range(len(self.caps)):
                if learned_at[i] < 0 or learned_row[i] < 0:
                    continue
                col = Rs[learned_row[i]:, i]
                okc = ~revised[learned_row[i]:, i] & np.isfinite(col)
                if not okc.any() or not np.isfinite(Rs[last, i]) or revised[last, i]:
                    continue
                best = float(np.max(col[okc]))
                fin = float(Rs[last, i])
                rec = {"best": best, "final": fin, "accessible": fin >= best - tol}
                if not rec["accessible"]:
                    h.call("load", path=path)
                    s = int(seg_of[learned_at[i]])
                    a = seg_start[s]
                    evs = [self._event(events[e], s) for e in range(a, min(a + self.cfg.recovery_budget_events,
                                                                           seg_end[s] + 1))]
                    h.call("observe_many", events=evs)
                    rec["recovered"] = self._curve_score(h, i, s)
                    rec["recoverable"] = bool(rec["recovered"] >= best - tol)
                out["caps"][str(i)] = rec
        except (LearnerDied, LearnerError) as e:
            h.kill()
            out["error"] = str(e)[:600]
        return out

"""Evaluator-compatible learners built from clr.components (PROTOCOL §1 contract: observe / predict / state_dict /
load_state_dict / resources; built in the learner process by ``build(public_spec, **kwargs)``).

``ExpansionLearner`` (E-B7, DIRECTIVE §25 / §13): starts from the DECLARED initial feature map (affine [x, 1], public in
E-B7's public_info) with exact float64 evidence (Component B), and grows its representation task-free: every
``check_every`` samples it runs the Component-A admission transaction on the most recent window (prequential, i.e.
out-of-sample, residual statistics for step 1; k-fold dev usefulness for step 3) over a seeded list of random-feature
candidates, and the VARIANT decides how historical statistics are reconstructed:

  fixed           never expands (the declared initial representation)
  zerofill        dense RFF candidates, cross-statistics zero-filled WITHOUT a certificate (labelled
                  "approximate:zero-filled-UNCERTIFIED" — the naive arm the directive forbids as a silent default)
  certzero        candidates gated to be exactly zero on the box of every row that has left the window (support
                  certificate); window rows backfilled exactly — Case 1, exact, no archive beyond the window
  backfill        dense RFF candidates, exact Case-2 backfill from a full raw archive
  approx          dense RFF candidates, Horvitz-Thompson backfill from a reservoir of ``approx_capacity`` rows
                  (labelled approximate, error proxy measured, positive-definiteness checked)
  residual        protected residual modules: the shared evidence is FROZEN at the first admission (its W persisted
                  and declared as a protected unit to the evaluator); each admitted family gets its own evidence fitted
                  to the residual of everything before it (window rows + later data); prediction = base + modules
  residual_gated  as residual, but the module families are gated to zero on the evicted-history box
  joint           same decisions as backfill, but predictions come from a from-scratch ridge refit (QR) on the full
                  archive over the current features at every change ("joint retraining")

Every variant also keeps a ``window`` of recent rows and a ``probes`` reservoir (old-capability check, step 6); all
of it is counted in ``persistent_bytes`` (E-B12 accounting).
"""
from __future__ import annotations

import copy
import hashlib
import json
from typing import Optional

import numpy as np

from ..analytic import ridge_joint
from ..core import BaseLearner
from .admission import AdmissionPolicy, AdmissionTransaction, residual_gain
from .evidence import LinearEvidence
from .registry import (FeatureFamily, FeatureRegistry, FullArchive, ReservoirArchive, WindowBuffer, affine_family,
                       random_family)

Array = np.ndarray
VARIANTS = ("fixed", "zerofill", "certzero", "backfill", "approx", "residual", "residual_gated", "joint")


def _seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:4], "little")


class ExpansionLearner(BaseLearner):
    def __init__(self, in_dim: int, out_dim: int, kind: str = "regression", variant: str = "backfill", seed: int = 0,
                 lam: float = 1e-3, check_every: int = 160, window: int = 320, probe_capacity: int = 128,
                 approx_capacity: int = 256, cand_width: int = 64, cand_scales=(1.0, 2.0, 4.0),
                 max_admissions: int = 4, gate_margin: float = 0.5, min_dev_gain: float = 0.2,
                 old_tol_rel: float = 0.25, mismatch_ratio: float = 1.5, initial_map: str = "affine",
                 psd_repair: bool = True):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        if kind != "regression":
            raise ValueError("ExpansionLearner: regression only")
        if initial_map != "affine":
            raise ValueError("only the affine declared initial map is implemented")
        self.in_dim, self.out_dim, self.variant, self.seed = int(in_dim), int(out_dim), variant, int(seed)
        self.cfg = dict(lam=float(lam), check_every=int(check_every), window=int(window),
                        probe_capacity=int(probe_capacity), approx_capacity=int(approx_capacity),
                        cand_width=int(cand_width), cand_scales=[float(s) for s in cand_scales],
                        max_admissions=int(max_admissions), gate_margin=float(gate_margin),
                        min_dev_gain=float(min_dev_gain), old_tol_rel=float(old_tol_rel),
                        mismatch_ratio=float(mismatch_ratio), psd_repair=bool(psd_repair))
        self.name = f"expansion[{variant}]"
        self.reg = FeatureRegistry(self.in_dim)
        self.reg._append(affine_family(self.in_dim), {"label": "declared initial map"})
        self.ev = LinearEvidence(self.reg.width, self.out_dim, lam=lam, a0=1.0, b0=1e-4, name="shared")
        self.win = WindowBuffer(self.in_dim, self.out_dim, self.cfg["window"])
        self.probes = ReservoirArchive(self.in_dim, self.out_dim, self.cfg["probe_capacity"], seed=_seed(seed, "p"))
        self.archive = None
        if variant in ("backfill", "joint"):
            self.archive = FullArchive(self.in_dim, self.out_dim)
        elif variant == "approx":
            self.archive = ReservoirArchive(self.in_dim, self.out_dim, self.cfg["approx_capacity"],
                                            seed=_seed(seed, "a"))
        self.modules: list[dict] = []      # residual variants: {"family": FeatureFamily, "ev": LinearEvidence}
        self.frozen = False
        self.z2: list[float] = []          # prequential squared standardised residuals of the window rows
        self.nu: list[float] = []
        self.n_events = 0
        self.since_check = 0
        self.admissions: list[dict] = []
        self.attempts = 0
        self.attempt_log: list[dict] = []
        self.base_ckpt: Optional[dict] = None
        self._Wjoint: Optional[Array] = None

    # =================================================================================================================
    def _base_pred(self, x: Array) -> Array:
        return self.ev.predict(self.reg.features(x))

    def _mods_pred(self, x: Array) -> Array:
        out = np.zeros((len(x), self.out_dim))
        for m in self.modules:
            out = out + m["ev"].predict(m["family"](x))
        return out

    def _pred(self, x: Array) -> Array:
        if self.variant == "joint" and len(self.reg.families) > 1:
            if self._Wjoint is None:
                X, Y, w = self.archive.data()
                self._Wjoint = ridge_joint(self.reg.features(X), Y, self.cfg["lam"])
            return self.reg.features(x) @ self._Wjoint
        out = self._base_pred(x)
        for m in self.modules:
            out = out + m["ev"].predict(m["family"](x))
        return out

    def observe(self, x, y, task_id=None):
        x = np.asarray(x, np.float64).reshape(-1, self.in_dim)
        y = np.asarray(y, np.float64).reshape(len(x), self.out_dim)
        # prequential residuals (before the update): out-of-sample evidence for admission step 1
        if self.variant != "fixed":
            if self.modules:
                mean = self._pred(x)
                u = self.ev.predict_uncertainty(self.reg.features(x))
                scale2 = u["scale2"]
            else:
                u = self.ev.predict_uncertainty(self.reg.features(x))
                mean, scale2 = u["mean"], u["scale2"]
            r2 = ((y - mean) ** 2 / scale2).mean(axis=1)
            self.z2.extend(r2.tolist())
            self.nu.extend([float(u["dof"])] * len(x))
            keep = self.cfg["window"]
            self.z2, self.nu = self.z2[-keep:], self.nu[-keep:]
        eid = f"ev{self.n_events}"
        if self.frozen:
            resid = y - self._base_pred(x)
            for m in self.modules[:-1]:
                resid = resid - m["ev"].predict(m["family"](x))
            last = self.modules[-1]
            last["ev"].observe(last["family"](x), resid, eid)
            last["ev"].commit_update()
        else:
            self.ev.observe(self.reg.features(x), y, eid)
            self.ev.commit_update()
        self.win.add(x, y)
        self.probes.add(x, y)
        if self.archive is not None:
            self.archive.add(x, y)
        self._Wjoint = None
        self.n_events += 1
        self.n_observed += len(x)
        self.since_check += len(x)
        d = self.ev.d
        self.train_flops += 2.0 * len(x) * d * (d + self.out_dim)
        if (self.variant != "fixed" and self.since_check >= self.cfg["check_every"]
                and len(self.admissions) < self.cfg["max_admissions"] and len(self.win.X) >= self.cfg["check_every"]):
            self.since_check = 0
            self._check()

    # =================================================================================================================
    def _candidates(self) -> list[FeatureFamily]:
        gated = self.variant in ("certzero", "residual_gated")
        gate = None
        if gated:
            if self.win.evicted.empty:
                return []
            gate = {"lo": self.win.evicted.lo.copy(), "hi": self.win.evicted.hi.copy(),
                    "margin": self.cfg["gate_margin"]}
        out = []
        for j, s in enumerate(self.cfg["cand_scales"]):
            sd = _seed(self.seed, "cand", self.attempts, j)
            out.append(random_family("rff", self.in_dim, self.cfg["cand_width"], s, sd, gate=gate,
                                     provenance={"created_by": f"ExpansionLearner[{self.variant}] proposal",
                                                 "attempt": self.attempts, "scale": s, "seed": sd}))
        return out

    def _check(self) -> None:
        n = self.cfg["check_every"]
        Xd, Yd = self.win.X[-n:], self.win.Y[-n:]
        z2 = np.asarray(self.z2[-n:])
        nu = float(np.mean(self.nu[-n:])) if self.nu else 3.0
        preq = {"z2_mean": float(z2.mean()) if len(z2) else 0.0,
                "z2_expected": float(nu / (nu - 2.0)) if nu > 2 else float("inf"), "ks_p": 1.0, "n": int(len(z2))}
        cands = self._candidates()
        if not cands:
            return
        self.attempts += 1
        # pre-select the most useful candidate on the dev window (the transaction re-checks it)
        tgt = Yd - self._mods_pred(Xd)              # what the shared evidence + a new family must explain
        R = tgt - self._base_pred(Xd)
        gains = [residual_gain(c(Xd), R, 1e-3, 4)[0] for c in cands]
        cand = cands[int(np.argmax(gains))]
        pol = AdmissionPolicy(mismatch_ratio=self.cfg["mismatch_ratio"], min_dev_gain=self.cfg["min_dev_gain"],
                              lam_dev=1e-3, old_tol_rel=self.cfg["old_tol_rel"], old_tol_abs=1e-4,
                              allow_uncertified_zero_fill=self.variant == "zerofill",
                              on_old_regression="reject", psd_repair=bool(self.cfg.get("psd_repair", True)))
        mode = {"zerofill": "zero_fill", "certzero": "case1_window", "backfill": "backfill", "joint": "backfill",
                "approx": "reservoir"}.get(self.variant, "auto")
        isolate = self.variant in ("residual", "residual_gated")
        olds = [("history_reservoir", self.probes.X, self.probes.Y)] if len(self.probes.X) else []
        tx = AdmissionTransaction(self.reg, self.ev, archive=self.archive, window=self.win, policy=pol,
                                  seed=_seed(self.seed, "tx", self.attempts))
        if isolate:
            # dev usefulness on the residual of the current (base + modules) predictor
            res = tx.run(cand, (Xd, tgt), olds, mode=mode, prequential=preq, isolate_only=True)
        else:
            res = tx.run(cand, (Xd, Yd), olds, mode=mode, prequential=preq)
        summary = {"event": self.n_events, "n_seen": self.n_observed, "decision": res.decision,
                   "label": res.record.get("label"), "reason": res.record.get("reason"),
                   "family": cand.name, "family_id": cand.family_id,
                   "dev_gain": res.record["steps"].get("3_dev", {}).get("gain"),
                   "z2_ratio": preq["z2_mean"] / max(preq["z2_expected"], 1e-12),
                   "measured_error": res.record["steps"].get("4_reconstruct", {}).get("measured_error"),
                   "old_check": res.record["steps"].get("6_old_and_transfer", {}).get("old")}
        self.attempt_log.append({k: summary[k] for k in ("event", "decision", "label", "reason", "dev_gain",
                                                          "z2_ratio")})
        self.attempt_log = self.attempt_log[-64:]
        if res.decision == "commit":
            self.ev = res.evidence
            self.admissions.append(summary)
        elif res.decision != "isolate" and isolate and not self.frozen:
            # protected residual: the base is committed only at checks that found no systematic residual; rows since
            # that checkpoint stay provisional (they are in the window and go to the module if one is admitted)
            self.base_ckpt = copy.deepcopy(self.ev.state_dict())
        elif res.decision == "isolate" and isolate:
            if not self.frozen and self.base_ckpt is not None:
                self.ev = LinearEvidence.from_state_dict(self.base_ckpt)   # roll back to the last clean checkpoint
            fam = cand
            mev = LinearEvidence(fam.out_dim, self.out_dim, lam=self.cfg["lam"], name=f"module{len(self.modules)}")
            resid = self.win.Y - self._pred(self.win.X)      # residual of everything before this module
            mev.observe(fam(self.win.X), resid, f"init-window@{self.n_events}")
            mev.commit_update()
            self.modules.append({"family": fam, "ev": mev})
            self.frozen = True
            self.admissions.append(summary)
        self.last_attempt = summary

    # =================================================================================================================
    def predict(self, x, task_id=None):
        return self._pred(np.asarray(x, np.float64).reshape(-1, self.in_dim))

    def state_dict(self) -> dict:
        sd = {"variant": self.variant, "seed": self.seed, "cfg": json.dumps(self.cfg),
              "registry": self.reg.state_dict(), "evidence": self.ev.state_dict(), "window": self.win.state_dict(),
              "probes": self.probes.state_dict(), "frozen": bool(self.frozen), "z2": np.asarray(self.z2, float),
              "nu": np.asarray(self.nu, float), "n_events": int(self.n_events), "since_check": int(self.since_check),
              "attempts": int(self.attempts), "admissions": json.dumps(self.admissions, default=str),
              "attempt_log": json.dumps(self.attempt_log, default=str), "base_ckpt": self.base_ckpt,
              "n_observed": int(self.n_observed), "train_flops": float(self.train_flops),
              "modules": [{"family": m["family"].state(), "ev": m["ev"].state_dict()} for m in self.modules],
              "archive": None if self.archive is None else self.archive.state_dict()}
        return sd

    def load_state_dict(self, sd: dict) -> None:
        self.variant, self.seed = sd["variant"], int(sd["seed"])
        self.cfg = json.loads(sd["cfg"])
        self.reg = FeatureRegistry.from_state_dict(sd["registry"])
        self.ev = LinearEvidence.from_state_dict(sd["evidence"])
        self.win = WindowBuffer(self.in_dim, self.out_dim, self.cfg["window"])
        self.win.load_state_dict(sd["window"])
        self.probes = ReservoirArchive(self.in_dim, self.out_dim, self.cfg["probe_capacity"])
        self.probes.load_state_dict(sd["probes"])
        self.frozen = bool(sd["frozen"])
        self.z2, self.nu = list(np.asarray(sd["z2"]).tolist()), list(np.asarray(sd["nu"]).tolist())
        self.n_events, self.since_check = int(sd["n_events"]), int(sd["since_check"])
        self.attempts, self.admissions = int(sd["attempts"]), json.loads(sd["admissions"])
        self.attempt_log, self.base_ckpt = json.loads(sd["attempt_log"]), sd["base_ckpt"]
        self.n_observed, self.train_flops = int(sd["n_observed"]), float(sd["train_flops"])
        self.modules = [{"family": FeatureFamily.from_state(m["family"]), "ev": LinearEvidence.from_state_dict(m["ev"])}
                        for m in sd["modules"]]
        if sd["archive"] is not None:
            if self.variant == "approx":
                self.archive = ReservoirArchive(self.in_dim, self.out_dim, self.cfg["approx_capacity"])
            else:
                self.archive = FullArchive(self.in_dim, self.out_dim)
            self.archive.load_state_dict(sd["archive"])
        self._Wjoint = None

    def integrity_manifest(self) -> dict:
        """Residual variants: once frozen, the shared evidence's W (the protected base module) is a protected unit."""
        if not self.frozen:
            return {"protected": [], "deterministic": True}
        from ..verify import _digest_lines, _leaf_digest
        # self-report computed exactly as the evaluator recomputes it from the saved state (fixed after the
        # RES-G-EB7 dev run, which self-reported None and was therefore flagged integrity_false_report although the
        # evaluator's recomputed digests showed the unit unchanged at every row)
        dig = _digest_lines({"evidence.W": _leaf_digest(self.ev.W)})
        return {"protected": [{"name": "base_module_W", "keys": ["evidence.W"], "digest": dig,
                               "note": "frozen at the first isolated admission"}], "deterministic": True}

    def resources(self) -> dict:
        pb = self.ev.persistent_bytes()
        mod_b = sum(m["ev"].persistent_bytes()["total"] + m["family"].param_bytes() for m in self.modules)
        if self.base_ckpt is not None and not self.frozen:
            from ..core import nbytes_of
            mod_b += nbytes_of(self.base_ckpt)
        arch_b = 0 if self.archive is None else self.archive.nbytes()
        tot = (pb["total"] + self.reg.persistent_bytes() + self.win.nbytes() + self.probes.nbytes() + arch_b + mod_b
               + 16 * len(self.z2))
        n_params = self.ev.parameter_count() + sum(m["ev"].parameter_count() for m in self.modules)
        stored = len(self.win.X) + len(self.probes.X) + (0 if self.archive is None else
                                                          (self.archive.n if isinstance(self.archive, FullArchive)
                                                           else len(self.archive.X)))
        return {"n_params_total": int(n_params), "n_params_active": int(n_params), "persistent_bytes": int(tot),
                "stored_samples": int(stored), "train_flops": float(self.train_flops),
                "bytes_breakdown": {"evidence": pb, "registry": self.reg.persistent_bytes(),
                                    "window": self.win.nbytes(), "probes": self.probes.nbytes(), "archive": arch_b,
                                    "modules": mod_b},
                "n_families": len(self.reg.families), "n_modules": len(self.modules),
                "feature_width": self.reg.width, "taints": list(self.ev.taints),
                "admissions": self.admissions, "attempts": self.attempts,
                "notes": f"ExpansionLearner[{self.variant}]"}

    def diagnostics(self) -> dict:
        return {"admissions": self.admissions, "attempts": self.attempts, "taints": list(self.ev.taints),
                "families": [f.name for f in self.reg.families], "modules": [m["family"].name for m in self.modules]}


def build(public_spec: dict, variant: str = "backfill", seed: int = 0, **kw):
    """Learner factory for clr.evalx manifests: ``clr.components.learners:build``."""
    in_dim, out_dim, kind = int(public_spec["in_dim"]), int(public_spec["out_dim"]), public_spec["kind"]
    if variant == "memory":
        from .sparse_memory import build_memory
        return build_memory(public_spec, seed=seed, **kw)
    return ExpansionLearner(in_dim, out_dim, kind, variant=variant, seed=seed, **kw)

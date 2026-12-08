"""RES-F-H3BOTH: rerun H3's 100-task streams with the `both` projection operator (Q-H3-3, Q-R2PROT-4, D-R2PROT-2).

Identical to proposals/H3/proto/exp_streams.py (same streams, seeds, learners, RunConfig, BOUNDARIES setting) except
  * the optimiser projects the raw gradient before the Adam moment update AND the committed displacement
    (`proj="both"`) instead of the committed displacement only (H3's default `proj="disp"`);
  * a logging subclass of H3's `Opt` records the section-18 monitors per task (energy removed from the gradient by the
    projection, proposed vs committed displacement norm, per site).
H3's own code is imported read-only; nothing under proposals/H3 is modified.

Usage (from the research root):
  PYTHONPATH=src taskset -c 51 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      /workspace/venvs/clr/bin/python experiments/RES-F-H3BOTH/run.py queue
  ... run.py one <stream> <learner> <seed>
Results: results/RES-F/H3BOTH/<stream>__<learner>-both__<seed>.json (+ .DONE marker written last, atomically).
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
H3 = os.path.join(ROOT, "proposals", "H3", "proto")
sys.path.insert(0, H3)
sys.path.insert(0, os.path.join(ROOT, "src"))
OUT = os.path.join(ROOT, "results", "RES-F", "H3BOTH")

import torch  # noqa: E402

torch.set_num_threads(1)

import exp_streams as XS  # noqa: E402  (H3, read-only)
import nsp  # noqa: E402               (H3, read-only)

# queue order: cheapest decisive cells first, so an interruption still leaves complete paired comparisons
JOBS = ([("cig", l, s) for s in (0, 1, 2) for l in ("nsp-probe-m2", "nsp-probe", "kns-ridge-m2", "nsp-exact")]
        + [("perm", l, s) for s in (0,) for l in ("nsp-probe-m2", "nsp-probe", "kns-ridge-m2")]
        + [("perm", l, s) for s in (1,) for l in ("nsp-probe-m2", "kns-ridge-m2")])
# deviation (registry, 22:5x UTC): extension after the registered queue finished early
JOBS_EXT = ([("perm", "nsp-probe", 1), ("perm", "nsp-probe-m2", 2), ("perm", "kns-ridge-m2", 2),
             ("perm", "nsp-probe", 2), ("perm", "nsp-exact", 0)])


class LogOpt(nsp.Opt):
    """H3's Opt with identical arithmetic plus per-site monitors (accumulated until `pop()`)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._acc = None

    def _blank(self):
        L = len(self.p)
        return {"steps": 0, "g2": [0.0] * L, "g2_kept": [0.0] * L, "d2_prop": [0.0] * L, "d2_comm": [0.0] * L}

    def step(self, protector):
        if self._acc is None:
            self._acc = self._blank()
        a = self._acc
        a["steps"] += 1
        self.t += 1
        disps = []
        with torch.no_grad():
            for l, p in enumerate(self.p):
                g_raw = p.grad.detach().clone()
                g = g_raw
                if protector is not None and self.proj in ("grad", "both"):
                    g = protector.project(l, g)
                gk = protector.project(l, g_raw) if protector is not None else g_raw
                a["g2"][l] += float((g_raw * g_raw).sum())
                a["g2_kept"][l] += float((gk * gk).sum())
                if self.kind in ("adam", "adamw"):
                    self.m[l].mul_(self.b1).add_((1 - self.b1) * g)
                    self.v[l].mul_(self.b2).add_((1 - self.b2) * g * g)
                    mh = self.m[l] / (1 - self.b1 ** self.t)
                    vh = self.v[l] / (1 - self.b2 ** self.t)
                    d = -self.lr * mh / (vh.sqrt() + self.eps)
                elif self.kind == "sgd":
                    d = -self.lr * g
                elif self.kind == "momentum":
                    self.m[l].mul_(self.b1).add_(g)
                    d = -self.lr * self.m[l]
                else:
                    raise ValueError(self.kind)
                if self.wd:
                    d = d - self.lr * self.wd * p
                a["d2_prop"][l] += float((d * d).sum())
                if protector is not None and self.proj in ("disp", "both"):
                    d = protector.project(l, d)
                a["d2_comm"][l] += float((d * d).sum())
                p.add_(d)
                p.grad = None
                disps.append(d)
        return disps

    def pop(self):
        a, self._acc = self._acc, None
        if a is None:
            return None
        return {"steps": a["steps"],
                "grad_energy_kept_frac": [gk / g if g > 0 else None for g, gk in zip(a["g2"], a["g2_kept"])],
                "disp_energy_kept_frac": [c / p if p > 0 else None for p, c in zip(a["d2_prop"], a["d2_comm"])],
                "committed_over_proposed_norm": [float(np.sqrt(c / p)) if p > 0 else None
                                                 for p, c in zip(a["d2_prop"], a["d2_comm"])]}


def run_one(stream: str, learner: str, seed: int) -> dict:
    builder, rc, _ = XS.STREAMS[stream]
    full = builder(seed)
    L, setting = XS.build(stream, learner, seed, full)
    assert L.cfg["proj"] == "disp"                    # H3's default; we change exactly this one setting
    L.cfg["proj"] = "both"
    L.name = L.name + "-both"
    old = L.opt
    L.opt = LogOpt(L.net.W, L.cfg["opt"], L.cfg["lr"], wd=L.cfg["wd"], proj="both")
    del old
    monitors = []
    orig_end = L.end_task

    def end_task(task_id=None):                     # record the section-18 monitors of the finished task
        m = L.opt.pop()
        orig_end(task_id)
        rec = dict(L.log[-1]) if L.log else {}
        monitors.append({"task": len(monitors), "opt": m, "rank": rec.get("rank"), "nullity": rec.get("nullity"),
                         "resid_frac_before": rec.get("resid_frac_before")})

    L.end_task = end_task
    from clr.core import RunConfig, run_stream
    cfg = RunConfig(seed=seed, eval_every=10, curve_points=4, max_eval=200, **rc)
    t0 = time.time()
    r = run_stream(L, full, setting, cfg)
    out = {"stream": stream, "learner": learner + "-both", "base_learner": learner, "seed": seed,
           "setting": setting.label, "proj": "both", "result": r.to_json(), "monitors": monitors}
    out["audit"] = L.audit_report()
    out["log"] = L.log
    if L.cfg["router"] == "ridge":
        out["routing_acc"] = L.routing_accuracy(full.tasks)
    out["wall_s"] = time.time() - t0
    out["threads"] = torch.get_num_threads()
    return out


def path_of(s, l, sd):
    return os.path.join(OUT, f"{s}__{l}-both__{sd}.json")


def write_atomic(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def main(argv):
    os.makedirs(OUT, exist_ok=True)
    if argv[0] == "one":
        jobs = [(argv[1], argv[2], int(argv[3]))]
    elif argv[0] == "ext":
        jobs = JOBS + JOBS_EXT
    else:
        jobs = JOBS
    for s, l, sd in jobs:
        p = path_of(s, l, sd)
        if os.path.exists(p + ".DONE"):
            print("skip", s, l, sd, flush=True)
            continue
        print("start", s, l, sd, time.strftime("%H:%M:%S"), flush=True)
        try:
            res = run_one(s, l, sd)
            write_atomic(p, res)
            write_atomic(p + ".DONE", {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                       "wall_s": res["wall_s"]})
            print("done", s, l, sd, round(res["wall_s"], 1), flush=True)
        except Exception:
            write_atomic(p + ".FAILED", {"traceback": traceback.format_exc()})
            print("FAILED", s, l, sd, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["queue"])

"""R2-PROT on H3: how much plasticity does committed-displacement projection remove, and what do exact anchors buy
end-to-end? (DIRECTIVE §18 monitors; §5.2; §11 A/B/C; H3 Thm A1/A3, Prop C1)

Instrumented H3 learners (proposals/H3/proto/learners.py, unchanged; only the optimiser is subclassed to LOG) on
class-incremental Gaussians (cig) and permuted digits (perm), seed 0, task-agnostic (BOUNDARIES):
  ft+shadow      Adam, no projection; a shadow exact protector receives the same 10 anchors/task (counterfactual)
  nsp10-disp     exact protector, 10 anchors/task, project committed displacement (H3's operator)
  nsp10-grad     same, project raw gradient only (Prop A2: not exact for Adam)
  nsp10-both     same, project gradient and committed displacement
  nsp2-disp      2 anchors/task
  kns2-ridge     binary keys + 2 anchors/task + task-agnostic ridge router (H3's best: kns-ridge-m2)
Per step and layer: raw-gradient energy outside the protected span (kept fraction), proposed-displacement energy kept
after projection (feasible update fraction), committed displacement norm. Per task: nullity, new-task residual
energy at every site (Thm A3), just-trained accuracy, anchor drift via the STORED computation (context given) and
END-TO-END (routed prediction, Prop C1), and old-task test accuracy (forgetting), all from the same run.

Run (from research root):
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  PYTHONPATH=src taskset -c 49 /workspace/venvs/clr/bin/python reviews/R2/checks/R2-PROT_on_H3_plasticity.py
Output: reviews/R2/checks/R2-PROT_on_H3_plasticity.json (+ .out)
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
H3 = os.path.join(ROOT, "proposals", "H3", "proto")
sys.path.insert(0, H3)
sys.path.insert(0, os.path.join(ROOT, "src"))
torch.set_num_threads(1)
from nsp import Opt  # noqa: E402
from learners import H3Learner  # noqa: E402
from clr import streams as S  # noqa: E402
from clr.core import BOUNDARIES, RunConfig, run_stream, score  # noqa: E402

OUT = os.path.join(HERE, "R2-PROT_on_H3_plasticity.json")


class LogOpt(Opt):
    """Opt.step copied verbatim, plus energy bookkeeping (no change to the committed update)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.acc = None

    def new_acc(self, L):
        self.acc = {"steps": 0, "g": np.zeros(L), "g_kept": np.zeros(L), "d": np.zeros(L), "d_kept": np.zeros(L),
                    "d_comm": np.zeros(L), "cum": [torch.zeros_like(p) for p in self.p]}

    def step(self, protector):
        self.t += 1
        disps = []
        a = self.acc
        with torch.no_grad():
            for l, p in enumerate(self.p):
                g = p.grad.detach().clone()
                if a is not None and protector is not None:
                    a["g"][l] += float((g * g).sum())
                    gp = protector.project(l, g)
                    a["g_kept"][l] += float((gp * gp).sum())
                if protector is not None and self.proj in ("grad", "both"):
                    g = protector.project(l, g)
                if self.kind == "sgd":
                    d = -self.lr * g
                elif self.kind == "momentum":
                    self.m[l].mul_(self.b1).add_(g)
                    d = -self.lr * self.m[l]
                elif self.kind in ("adam", "adamw"):
                    self.m[l].mul_(self.b1).add_((1 - self.b1) * g)
                    self.v[l].mul_(self.b2).add_((1 - self.b2) * g * g)
                    mh = self.m[l] / (1 - self.b1 ** self.t)
                    vh = self.v[l] / (1 - self.b2 ** self.t)
                    d = -self.lr * mh / (vh.sqrt() + self.eps)
                else:
                    raise ValueError(self.kind)
                if self.wd:
                    d = d - self.lr * self.wd * p
                if a is not None and protector is not None:
                    a["d"][l] += float((d * d).sum())
                    dp = protector.project(l, d)
                    a["d_kept"][l] += float((dp * dp).sum())
                if protector is not None and self.proj in ("disp", "both"):
                    d = protector.project(l, d)
                if a is not None:
                    a["d_comm"][l] += float((d * d).sum())
                    a["cum"][l] += d
                p.add_(d)
                p.grad = None
                disps.append(d)
            if a is not None:
                a["steps"] += 1
        return disps


class Inst:
    def __init__(self, L: H3Learner, stream):
        self.L, self.stream, self.name = L, stream, L.name
        c = L.cfg
        L.opt = LogOpt(L.net.W, c["opt"], c["lr"], wd=c["wd"], proj=c["proj"])
        L.opt.new_acc(L.net.L)
        self.t = 0
        self.log = []

    def observe(self, x, y, task_id=None):
        self.L.observe(x, y, task_id)

    def predict(self, x, task_id=None):
        return self.L.predict(x, task_id)

    def resources(self):
        return self.L.resources()

    def end_task(self, task_id=None):
        L, task = self.L, self.stream.tasks[self.t]
        a = L.opt.acc
        rec = {"task": self.t}
        ctx = L._ctx_train()
        with torch.no_grad():
            _, ins = L.net.forward(task.x_train, ctx, return_inputs=True)
        if L.prot is not None:
            rec["new_task_resid_frac_per_site"] = [round(L.prot.residual_fraction(l, h), 4) for l, h in enumerate(ins)]
            rec["nullity_before"] = L.prot.nullity()
        n = max(a["steps"], 1)
        rec["grad_energy_kept_frac"] = [round(float(x / max(y, 1e-300)), 4) for x, y in zip(a["g_kept"], a["g"])]
        rec["disp_energy_kept_frac"] = [round(float(x / max(y, 1e-300)), 4) for x, y in zip(a["d_kept"], a["d"])]
        rec["committed_vs_proposed_norm"] = [round(float(np.sqrt(x / max(y, 1e-300))), 4)
                                             for x, y in zip(a["d_comm"], a["d"])]
        rec["cum_committed_norm"] = [round(float(c.norm()), 4) for c in a["cum"]]
        rec["steps"] = a["steps"]
        rec["just_trained_acc"] = float(score(task.kind, L.predict(task.x_test[:200]), task.y_test[:200]))
        L.end_task(task_id)
        L.opt.new_acc(L.net.L)
        # anchors: stored computation (context given) and end-to-end (routed)
        st_dev, e2e_dev, e2e_flip, route_wrong, n_anchor = 0.0, 0.0, 0, 0, 0
        with torch.no_grad():
            for P, c, ref in L.audit:
                now = L.net.forward(P, c).numpy()
                sc = max(np.abs(ref).max(), 1e-12)
                st_dev = max(st_dev, float(np.abs(now - ref).max() / sc))
                e2e = L.predict(P)
                e2e_dev = max(e2e_dev, float(np.abs(e2e - ref).max() / sc))
                e2e_flip += int((e2e.argmax(1) != ref.argmax(1)).sum())
                if L.cfg["key_kind"] != "none":
                    route_wrong += int((L.route(P) != c).sum())
                n_anchor += len(P)
        rec.update({"anchors": n_anchor, "anchor_stored_max_rel_dev": st_dev, "anchor_end_to_end_max_rel_dev": e2e_dev,
                    "anchor_end_to_end_argmax_flips": e2e_flip, "anchor_route_wrong": route_wrong})
        if L.prot is not None:
            rec["nullity_after"] = L.prot.nullity()
        self.log.append(rec)
        self.t += 1


def make(kind, st, seed, lr):
    common = dict(in_dim=st.in_dim, out_dim=st.out_dim, classification=True, seed=seed, lr=lr, hidden=(256, 256))
    if kind == "ft+shadow":
        return H3Learner(name=kind, protect="exact", protect_set=10, proj="none", **common)
    if kind.startswith("nsp10-"):
        return H3Learner(name=kind, protect="exact", protect_set=10, proj=kind.split("-")[1], **common)
    if kind == "nsp2-disp":
        return H3Learner(name=kind, protect="exact", protect_set=2, **common)
    if kind == "kns2-ridge":
        return H3Learner(name=kind, protect="exact", protect_set=2, key_kind="binary", router="ridge", **common)
    raise ValueError(kind)


def summarise(R, log):
    R = np.asarray(R)
    T = R.shape[1]
    final = R[-1]
    best = np.array([np.nanmax(R[i:, i]) for i in range(T)])   # rows are after task i, i+1, ... (eval_every=1)
    forg = best - final
    return {"final_acc_mean": float(np.mean(final)), "final_acc_min": float(np.min(final)),
            "forgetting_mean": float(np.mean(forg[:-1])), "forgetting_max": float(np.max(forg[:-1])),
            "just_trained_mean_first_half": float(np.mean([r["just_trained_acc"] for r in log[:T // 2]])),
            "just_trained_mean_second_half": float(np.mean([r["just_trained_acc"] for r in log[T // 2:]])),
            "max_anchor_stored_dev": max(r["anchor_stored_max_rel_dev"] for r in log),
            "max_anchor_end_to_end_dev": max(r["anchor_end_to_end_max_rel_dev"] for r in log),
            "final_anchor_end_to_end_argmax_flips": log[-1]["anchor_end_to_end_argmax_flips"],
            "final_anchor_route_wrong": log[-1]["anchor_route_wrong"], "final_anchors": log[-1]["anchors"]}


def main():
    t0 = time.time()
    res = {"torch": torch.__version__, "runs": {}}
    if os.path.exists(OUT):
        res = json.load(open(OUT))
    plan = [("cig", lambda s: S.gaussian_class_incremental(20, 2, 32, seed=s), dict(epochs=10, batch_size=32), 1e-3),
            ("perm", lambda s: S.digits_permuted(12, seed=s), dict(epochs=2, batch_size=32), 1e-3)]
    kinds = ["ft+shadow", "nsp10-disp", "nsp10-grad", "nsp10-both", "nsp2-disp", "kns2-ridge"]
    for sname, builder, rc, lr, seed in [(a, b, c, d, s) for (a, b, c, d) in plan
                                         for s in ((0, 1, 2) if a == "cig" else (0,))]:
        st = builder(seed)
        for kind in kinds:
            key = f"{sname}/{kind}/s{seed}"
            if key in res["runs"]:
                continue
            t1 = time.time()
            L = make(kind, st, seed, lr)
            I = Inst(L, st)
            r = run_stream(I, st, BOUNDARIES, RunConfig(seed=seed, eval_every=1, curve_points=1, max_eval=200, **rc))
            out = {"summary": summarise(r.R, I.log), "per_task": I.log, "R_final_row": r.R[-1].tolist(),
                   "wall_s": time.time() - t1}
            res["runs"][key] = out
            print(key, json.dumps(out["summary"]), f"{out['wall_s']:.0f}s", flush=True)
            with open(OUT + ".tmp", "w") as f:
                json.dump(res, f, indent=1)
            os.replace(OUT + ".tmp", OUT)
    res["wall_s_total_this_invocation"] = time.time() - t0
    with open(OUT + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(OUT + ".tmp", OUT)


if __name__ == "__main__":
    main()

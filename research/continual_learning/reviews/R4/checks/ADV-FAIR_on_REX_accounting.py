"""ADV-FAIR (Round 4): REX matched-budget audit. Four parts, each resumable (one JSON per part in
reviews/R4/checks/ADV-FAIR_on_REX_accounting/), CPU 52, 1 thread.

  A  check-A streams (IMPL-N sanity cls / comp, NOT E-B): REX used 1.65-1.93x replay's bytes. Re-run replay with its
     buffer enlarged until its measured persistent bytes equal REX's (byte-matched), same protocol as
     SYN-SIMPLE checks/check_a_sanity_streams.py, seeds 0-2.
  B  check-B prototype (checks/rex2.py): bytes REX counts (persistent_bytes(), the DESIGN §3 formula) vs bytes it
     actually holds in arrays after a stream; plus stream rows vs archive / replay-buffer capacity at 1 MiB (does the
     budget bind at all?).
  C  training compute: process CPU seconds of the observe() loop (no evaluation) and the reported train_flops, REX-0
     vs byte-matched replay (E-B4 calib, E-B8 h1000, seed 0).
  D  validation-slice contamination: DESIGN §1.1 says V (arrival index = 0 mod 5) is "never used in gradient steps"
     and G3 relies on it, but §1.3 step 4 (and rex2.py:303-305) trains on every incoming row, V rows included.
     Count how many V rows were in a gradient step, and re-run with V rows held out of the incoming-row step
     (REX-0, E-B4 calib and E-B8 h1000, seeds 0-2) to see whether commit decisions and scores change.

    PYTHONPATH=src taskset -c 52 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      /workspace/venvs/clr/bin/python reviews/R4/checks/ADV-FAIR_on_REX_accounting.py [A|B|C|D ...]
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
REXDIR = os.path.join(ROOT, "reviews", "R3", "SYN-SIMPLE", "checks")
sys.path.insert(0, REXDIR)
OUT = os.path.join(HERE, "ADV-FAIR_on_REX_accounting")
os.makedirs(OUT, exist_ok=True)

import torch  # noqa: E402

torch.set_num_threads(1)
import clr.bench.calibrate as cal  # noqa: E402
from clr.bench import FAMILIES  # noqa: E402
from clr.core import nbytes_of  # noqa: E402

MiB = 2 ** 20
PRESETS = {("E-B1", "calib"): {}, ("E-B3", "calib"): {}, ("E-B4", "calib"): {}, ("E-B5", "history"): {"level": "history"},
           ("E-B6", "calib"): {}, ("E-B7", "calib"): {}, ("E-B9", "calib"): {},
           ("E-B8", "h1000"): {"n_shifts": 1000, "n_new_mech": 8, "p_new": 0.01, "delay_min": 100}}


def save(name, obj):
    p = os.path.join(OUT, name + ".json")
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cal._jsonable(obj), f, indent=1, default=float)
    os.replace(tmp, p)


def done(name):
    return os.path.exists(os.path.join(OUT, name + ".json"))


# ------------------------------------------------------------------------------------------------------------------
def part_a():
    from clr import BOUNDARIES, RunConfig, run_stream, streams
    from clr.neural_replay import Replay
    from rex import REX
    CFG = dict(batch_size=16, epochs=5, eval_every=1, curve_points=8)
    res = {}
    for name in ("cls", "comp"):
        for seed in (0, 1, 2):
            key = f"A_{name}_s{seed}"
            if done(key):
                res[key] = json.load(open(os.path.join(OUT, key + ".json")))
                continue
            if name == "cls":
                st, held = streams.gaussian_class_incremental(n_tasks=20, seed=seed), []
            else:
                st, held = streams.split_heldout(streams.compositional_nonlinear(n_tasks=50, seed=seed))
            M0 = 200 if name == "cls" else 500
            rex_bytes = REX(st.in_dim, st.out_dim, st.kind, archive=M0, lr=3e-3, steps=1, seed=seed,
                            commit_every=20, lam_phi=1.0).persistent_bytes()
            # replay bytes are affine in buffer capacity once Adam moments exist: measure at two capacities
            pts = []
            for M in (16, 64):
                L = Replay(st.in_dim, st.out_dim, st.kind, budget=M, lr=3e-3, seed=seed)
                t0 = st.tasks[0]
                L.observe(t0.x_train[:16], t0.y_train[:16])
                pts.append((M, L.resources()["persistent_bytes"]))
            slope = (pts[1][1] - pts[0][1]) / (pts[1][0] - pts[0][0])
            icpt = pts[0][1] - slope * pts[0][0]
            M_match = int((rex_bytes - icpt) // slope)
            L = Replay(st.in_dim, st.out_dim, st.kind, budget=M_match, lr=3e-3, seed=seed)
            r = run_stream(L, st, BOUNDARIES, RunConfig(seed=seed, **CFG))
            R = r.R
            final = R[-1]
            T = R.shape[1]
            forg = [max(0.0, np.nanmax(R[i:, i]) - final[i]) for i in range(T - 1)]
            rec = {"stream": name, "seed": seed, "rex_bytes": rex_bytes, "replay_M_matched": M_match,
                   "replay_bytes_matched": L.resources()["persistent_bytes"], "replay_bytes_per_row": slope,
                   "replay_fixed_bytes": icpt, "final": float(np.mean(final)), "min_task": float(np.min(final)),
                   "forget_mean": float(np.mean(forg)), "learn": float(np.mean([c[-1] for c in r.curves])),
                   "heldout": float(np.mean([t.score(L.predict(t.x_test)) for t in held])) if held else None,
                   "stream_rows": int(sum(len(t.x_train) for t in st.tasks))}
            save(key, rec)
            res[key] = rec
            print(key, rec, flush=True)
    return res


# ------------------------------------------------------------------------------------------------------------------
def alloc_breakdown(L):
    """bytes of every array / tensor the learner holds (persisted or needed to resume bitwise), by attribute."""
    out = {}
    for k, v in vars(L).items():
        if k in ("log",):
            continue
        if isinstance(v, torch.nn.Module):
            out[k] = sum(p.numel() * p.element_size() for p in v.parameters()) + \
                sum(b.numel() * b.element_size() for b in v.buffers())
        elif isinstance(v, torch.optim.Optimizer):
            out[k] = nbytes_of(v.state_dict())
        else:
            b = nbytes_of(v)
            if b:
                out[k] = b
    out["log (diagnostic, excluded from total)"] = nbytes_of(L.log) + 0
    return out


def part_b():
    from rex2 import budget_rule, from_budget
    res = {}
    for (fam, pre), cfg in PRESETS.items():
        for mode in ("rex0", "rexc"):
            key = f"B_{fam}_{pre}_{mode}"
            if done(key):
                res[key] = json.load(open(os.path.join(OUT, key + ".json")))
                continue
            ep = FAMILIES[fam].make(cfg, 0)
            dims = cal.dims_of(ep)
            out = dims["n_classes"] if dims["kind"] == "classification" else dims["out_dim"]
            rule = budget_rule(ep.in_dim, out, MiB, mode, dims["kind"] == "classification")
            L = from_budget(ep.in_dim, out, dims["kind"], MiB, mode, seed=0, lr=3e-3, steps=4, lam_phi=0.1)
            n_ev = min(len(ep.train_events), 60)          # enough to allocate Adam, fill the REX-C window
            for ev in ep.train_events[:n_ev]:
                L.observe(ev["x"], ev["y"])
            counted = L.persistent_bytes()
            br = alloc_breakdown(L)
            total = sum(v for k, v in br.items() if not k.startswith("log"))
            spec = {**cal.tuned_spec(fam, pre, "replay"), "hidden": cal.budget_specs(MiB, ep.in_dim, ep.out_dim)
                    ["replay"]["hidden"]}
            M_rep = cal.replay_buffer_for_budget(spec, ep, 0, MiB)
            N = int(sum(len(e["x"]) for e in ep.train_events))
            rec = {"family": fam, "preset": pre, "mode": mode, "rule": rule, "D": L.D, "H": L.H,
                   "counted_persistent_bytes": counted, "allocated_bytes": total,
                   "allocated_over_counted": total / counted, "allocated_breakdown": br,
                   "stream_rows": N, "rex_archive_rows": L.M, "replay_buffer_rows_at_1MiB": M_rep,
                   "budget_binds_rex": N > L.M, "budget_binds_replay": N > M_rep,
                   "note": "counted = DESIGN §3 formula as coded in rex2.persistent_bytes (packed A, int16 tag, no "
                           "stratum/event-index arrays, contexts in use only); allocated = arrays actually held"}
            save(key, rec)
            res[key] = rec
            print(key, {k: rec[k] for k in ("D", "counted_persistent_bytes", "allocated_bytes",
                                            "allocated_over_counted", "stream_rows", "rex_archive_rows",
                                            "replay_buffer_rows_at_1MiB")}, flush=True)
    return res


# ------------------------------------------------------------------------------------------------------------------
def part_c():
    from rex2 import from_budget
    res = {}
    for (fam, pre) in (("E-B4", "calib"), ("E-B8", "h1000")):
        key = f"C_{fam}_{pre}"
        if done(key):
            res[key] = json.load(open(os.path.join(OUT, key + ".json")))
            continue
        ep = FAMILIES[fam].make(PRESETS[(fam, pre)], 0)
        dims = cal.dims_of(ep)
        rec = {"family": fam, "preset": pre}
        for arm in ("rex0", "replay"):
            if arm == "rex0":
                L = from_budget(ep.in_dim, ep.out_dim, dims["kind"], MiB, "rex0", seed=0, lr=3e-3, steps=4,
                                lam_phi=0.1)
            else:
                base = cal.tuned_spec(fam, pre, "replay")
                spec = {**base, "hidden": cal.budget_specs(MiB, ep.in_dim, ep.out_dim)["replay"]["hidden"]}
                spec["budget"] = cal.replay_buffer_for_budget(spec, ep, 0, MiB)
                L = cal.build_learner(spec, dims, 0)
            t0 = time.process_time()
            for ev in ep.train_events:
                L.observe(ev["x"], ev["y"])
            cpu = time.process_time() - t0
            r = L.resources()
            rec[arm] = {"cpu_s_observe_loop": cpu, "reported_train_flops": r.get("train_flops"),
                        "commits": r.get("commits"), "rejects": r.get("rejects")}
        rec["cpu_ratio_rex_over_replay"] = rec["rex0"]["cpu_s_observe_loop"] / rec["replay"]["cpu_s_observe_loop"]
        rec["reported_flops_ratio_rex_over_replay"] = rec["rex0"]["reported_train_flops"] / \
            rec["replay"]["reported_train_flops"]
        save(key, rec)
        res[key] = rec
        print(key, rec, flush=True)
    return res


# ------------------------------------------------------------------------------------------------------------------
def make_holdout_class():
    import torch.nn.functional as F  # noqa: F401
    from rex2 import REX2

    class REX2HoldV(REX2):
        """REX2 with the validation slice really held out: incoming rows whose arrival index = 0 mod val_mod are
        archived (and enter the readout statistics, as in the original) but never enter a gradient step."""
        hold_v = True

        def observe(self, x, y, task_id=None):
            x = np.asarray(x, np.float32).reshape(len(x), -1)
            T = self._targets(y)
            Z = self._feat(self.dep, x)
            c = self._context_step(Z, T)
            C = self.ctx[c]
            if C["rows"] > 0:
                r2 = float(np.mean((Z @ self._solve(c) - T) ** 2))
                C["sig2"] = r2 if C["sig2"] is None else 0.9 * C["sig2"] + 0.1 * r2
            C["A"] += Z.T @ Z
            C["B"] += Z.T @ T
            C["dirty"] = True
            C["rows"] += len(x)
            C["last"] = self.events
            if self.K_max > 1:
                self.window.append((self.events, Z, T))
                self.window = self.window[-self.w:]
            arr = self.n_rows + np.arange(len(x))
            keep = (arr % self.val_mod) != 0 if self.hold_v else np.ones(len(x), bool)
            self.v_rows_trained = getattr(self, "v_rows_trained", 0) + int(((arr % self.val_mod) == 0)[keep].sum())
            self.v_rows_seen = getattr(self, "v_rows_seen", 0) + int(((arr % self.val_mod) == 0).sum())
            Xt = torch.as_tensor(x[keep])
            Yt = torch.as_tensor(np.asarray(y, np.int64).reshape(-1)[keep]) if self.kind == "classification" else \
                torch.as_tensor(T[keep].astype(np.float32))
            idx = np.arange(self.size)
            tr = idx[(self.aarr[:self.size] % self.val_mod) != 0]
            for _ in range(self.steps):
                Xb, Yb, tg = Xt, Yt, np.full(int(keep.sum()), c)
                if len(tr):
                    j = tr[self.rng.integers(0, len(tr), len(x))]
                    Xb = torch.cat([Xt, torch.as_tensor(self.ax[j])])
                    Yb = torch.cat([Yt, torch.as_tensor(self.ay[j])])
                    tg = np.concatenate([tg, self.atag[j]])
                if len(Xb) == 0:
                    continue
                self.opt.zero_grad(set_to_none=True)
                loss = self._work_loss(Xb, Yb, tg)
                loss.backward()
                self.opt.step()
                self.train_flops += 6.0 * sum(p.numel() for p in self.work.parameters()) * len(Xb)
            yy = np.asarray(y, np.int64).reshape(-1) if self.kind == "classification" else T.astype(np.float32)
            self._insert(x, yy, c)
            self.n_rows += len(x)
            self.n_observed += len(x)
            self.events += 1
            if self.commit_every and self.events % self.commit_every == 0:
                self._try_commit()

    return REX2HoldV


def part_d():
    from rex2 import budget_rule
    Cls = make_holdout_class()
    res = {}
    for (fam, pre) in (("E-B4", "calib"), ("E-B8", "h1000")):
        for variant in ("as_specified", "v_held_out"):
            for seed in (0, 1, 2):
                key = f"D_{fam}_{pre}_{variant}_s{seed}"
                if done(key):
                    res[key] = json.load(open(os.path.join(OUT, key + ".json")))
                    continue
                ep = FAMILIES[fam].make(PRESETS[(fam, pre)], seed)
                dims = cal.dims_of(ep)
                rule = budget_rule(ep.in_dim, ep.out_dim, MiB, "rex0", False)
                L = Cls(ep.in_dim, ep.out_dim, dims["kind"], H=rule["H"], psi=rule["psi"], skip=rule["skip"],
                        M=rule["M"], K_max=rule["K_max"], lr=3e-3, steps=4, lam_phi=0.1, seed=seed)
                L.hold_v = variant == "v_held_out"
                t0 = time.time()
                run = cal.run_episode(ep, L, prequential=False)
                s = cal.summarize(ep, run)
                gate = L.log["gate"]
                rec = {"family": fam, "preset": pre, "variant": variant, "seed": seed, "summary": s,
                       "commits": L.log["commits"], "rejects": L.log["rejects"], "rollbacks": L.log["rollbacks"],
                       "v_rows_seen": L.v_rows_seen, "v_rows_in_a_gradient_step": L.v_rows_trained,
                       "gate_accept_sequence": [g["accept"] for g in gate],
                       "gate_rel_gain_mean": float(np.mean([(g["old"] - g["cand"]) / g["old"] for g in gate
                                                            if "old" in g])) if any("old" in g for g in gate)
                       else None, "wall_s": time.time() - t0}
                save(key, rec)
                res[key] = rec
                print(key, {k: rec[k] for k in ("commits", "rejects", "v_rows_seen", "v_rows_in_a_gradient_step")},
                      s["final_mean"], f"{rec['wall_s']:.0f}s", flush=True)
    return res


if __name__ == "__main__":
    parts = sys.argv[1:] or ["A", "B", "C", "D"]
    for p in parts:
        {"A": part_a, "B": part_b, "C": part_c, "D": part_d}[p]()
    print("DONE", parts)

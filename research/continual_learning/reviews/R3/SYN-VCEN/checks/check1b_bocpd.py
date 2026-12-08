"""SYN-VCEN feasibility check 1b (post-registration; own synthetic streams). Follow-up to check 1, whose "full" arm
let the drift alternative absorb genuine A/B switches in 2/3 seeds. Hypothesis for the cause: check 1's "new"
hypothesis was a fresh prior predictive per batch (it never accumulates), while the drift shadow accumulates; the
design (DESIGN.md §1.3 step 2) specifies a BOCPD run-length "new" hypothesis instead. Here "new" = log-mean-exp over
candidate versions started at each of the last K batch boundaries (each accumulates from its start).
Arms: full_bocpd (robust t, EB prior, reliability, drift, BOCPD-new), bocpd_nodrift (same without drift), noalt (as
check 1). Same streams and seeds as check 1 (imported).
"""
import json, math, os, time
import numpy as np
from check1_assignment import NIG, RFF, make_streams, prior_loglik, latency, A0, B

K = 8


def run(stream, phi, arm, tau=10.0, mp=2, hz=1 / 64):
    full = arm != "noalt"; drift_on = arm == "full_bocpd"; cap = 4.0 if full else None
    vers, cur, shadow, cands = [], None, None, []
    streak_new, streak_re = 0, (None, 0)
    log = {"spawns": [], "switches": [], "rel": 0, "drift": 0, "assign": []}
    X, Y = stream["X"], stream["Y"]
    for t0 in range(0, len(Y), B):
        Z = phi(X[t0:t0 + B]); y = Y[t0:t0 + B]
        if not vers:
            v = NIG(Z.shape[1], A0, A0 - 1); v.add(Z, y); vers.append(v); cur = 0
            shadow = NIG(Z.shape[1], A0, A0 - 1); shadow.add(Z, y); log["assign"].append(0); continue
        b0 = float(np.median([v.sigma2() for v in vers])) * (A0 - 1) if full else (A0 - 1)
        H = {("reuse", i): v.loglik(Z, y, cap) for i, v in enumerate(vers)}
        if full:
            lls = [prior_loglik(Z, y, A0, b0, cap)] + [c.loglik(Z, y, cap) for c in cands]
            m = max(lls); H[("new", None)] = m + math.log(np.mean(np.exp(np.array(lls) - m)))
        else:
            H[("new", None)] = prior_loglik(Z, y, A0, b0, cap)
        prior = {k: (math.log(1 - hz) if k == ("reuse", cur) else
                     math.log(hz * 0.5 / max(1, len(vers) - 1)) if k[0] == "reuse" else math.log(hz * 0.5))
                 for k in H}
        if full:
            for kap in (2.0, 4.0):
                H[("rel", kap)] = vers[cur].loglik(Z, y, cap, scale=kap); prior[("rel", kap)] = math.log(hz * 0.25)
        if drift_on:
            H[("drift", None)] = shadow.loglik(Z, y, cap); prior[("drift", None)] = math.log(hz * 0.5)
        post = {k: H[k] + prior[k] for k in H}
        best = max(post, key=post.get); srt = sorted(post.values(), reverse=True); margin = srt[0] - srt[1]
        streak_new = streak_new + 1 if (best[0] == "new" and margin >= tau) else 0
        if best[0] == "reuse" and best[1] != cur:
            streak_re = (best[1], streak_re[1] + 1 if streak_re[0] == best[1] else 1)
        else:
            streak_re = (None, 0)
        # candidate versions (BOCPD-lite): every batch starts one; keep the last K
        if full:
            c = NIG(Z.shape[1], A0, b0); cands.append(c); cands = cands[-K:]
            for c in cands:
                c.add(Z, y)
        if streak_new >= mp:
            best_c = max(cands, key=lambda c: c.n) if full else None
            v = best_c if full else NIG(Z.shape[1], A0, b0)
            if not full:
                v.add(Z, y)
            vers.append(v); cur = len(vers) - 1; streak_new = 0; cands = []; log["spawns"].append(t0)
            shadow = NIG(Z.shape[1], A0, b0); shadow.add(Z, y); log["assign"].append(cur); continue
        if streak_re[1] >= mp:
            cur = streak_re[0]; streak_re = (None, 0); log["switches"].append(t0)
        w = None
        if best[0] == "rel":
            w = np.full(len(y), 1.0 / best[1] ** 2); log["rel"] += 1
        if best[0] == "drift":
            log["drift"] += 1
        vers[cur].add(Z, y, w)
        if drift_on:
            shadow.S *= 0.98; shadow.Bv *= 0.98; shadow.n *= 0.98; shadow.syy *= 0.98; shadow._dirty = True
            shadow.add(Z, y)
        log["assign"].append(cur)
    return len(vers), log


def main():
    t0 = time.time(); res = []
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "check1b.json")
    for seed in (0, 1, 2):
        streams = make_streams(seed); phi = RFF(np.random.default_rng(1000 + seed))
        for name, st in streams.items():
            for arm in ("full_bocpd", "bocpd_nodrift", "noalt"):
                nv, log = run(st, phi, arm)
                row = dict(seed=seed, stream=name, arm=arm, versions=nv, n_spawns=len(log["spawns"]),
                           n_switches=len(log["switches"]), rel_batches=log["rel"], drift_batches=log["drift"])
                if "phase" in st:
                    row["reid_latency_batches"] = latency(log, st["phase"])
                res.append(row); print(json.dumps(row), flush=True)
    tmp = out + ".tmp"
    json.dump({"rows": res, "wall_s": time.time() - t0, "numpy": np.__version__}, open(tmp, "w"), indent=1)
    os.replace(tmp, out); print("wall_s", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()

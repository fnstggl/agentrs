"""EXPLORATORY, POST HOC (written while R7-CONF-EB4 was running, after seeing partial sealed results in which routeL
scored 0.78 on one seed and 0.95-0.97 on others). Dev seeds only (2000-2039: never used for tuning or probes), in
process, NOT a registered result. Question: does routeL fail exactly when its DP-means routing merges two mechanisms,
and is that predicted by how close two mechanisms' cue means are? Uses the generator's PRIVATE fields (assignments,
cue means) for the analysis only; the learners never see them.
    PYTHONPATH=src taskset -c <cpu> python experiments/R7-PLAN/diag_routes_dev.py [n_seeds] > logs/diag_routes_dev.txt"""
import json, sys, time
import numpy as np
sys.path.insert(0, "experiments/R6-PLAN/learners"); sys.path.insert(0, "experiments/R7-PLAN/learners")
import r7lb
from clr.baselines import build as bbuild
from clr.bench import make
from clr.core import score
from clr.evalx.episodes import public_spec

N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
sel = json.load(open("results/R7-EB4/tuning/EB4X/SELECTION.json"))["selected"]["calib/routeL"]["kwargs"]
rows = []
for seed in range(2000, 2000 + N):
    ep = make("E-B4", {}, seed=seed); ps = public_spec(ep); xl = ep.public_info["x_layout"]
    pv = ep.private
    mu = np.asarray(pv["cue_means"]); K = len(mu)
    dmin = min(float(np.linalg.norm(mu[a] - mu[b])) for a in range(K) for b in range(a + 1, K))
    # true mechanism of every training slot sample: task t (n_train rows, in order) uses pool[seq[t]]
    n_train = ep.config["n_train"]
    truth = np.concatenate([np.tile(np.asarray(pv["pool"][i]), (n_train, 1)).reshape(-1) for i in pv["task_sequence"]])
    out = {"seed": seed, "cue_min_dist": round(dmin, 3)}
    for name, tau in (("sel", sel["tau"]), ("t0.8", 0.8)):
        L = r7lb.build(ps, arm="routeL", x_layout=xl, width=126, max_routes=16, lam=sel["lam"], scale=sel["scale"], tau=tau)
        assign = []
        for e in ep.train_events:
            G = L.S_.stack(np.asarray(e["x"]), L.S_.ctx)
            before = L.n_routes
            L.observe(e["x"], e["y"])
        # reconstruct insertion assignments by replaying the same DP-means on the cue stream (deterministic)
        R = r7lb.build(ps, arm="routeL", x_layout=xl, width=4, max_routes=16, tau=tau)
        for e in ep.train_events:
            assign.append(R._assign(R.S_.stack(np.asarray(e["x"]), R.S_.ctx)))
        a = np.concatenate(assign)
        assert len(a) == len(truth)
        mixed = 0
        for r in range(R.n_routes):
            c = np.bincount(truth[a == r], minlength=K)
            if c.sum() and np.sort(c)[-2] > 0.2 * c.sum():
                mixed += 1
        purity = sum(np.bincount(truth[a == r], minlength=K).max() for r in range(R.n_routes)) / len(a)
        sc = np.mean([score("regression", L.predict(c.splits["dev_anchor"][0]), c.splits["dev_anchor"][1])
                      for c in ep.capabilities if c.learned_at is not None])
        out[name] = {"score": round(float(sc), 3), "routes": int(R.n_routes), "mixed_routes": mixed,
                     "purity": round(float(purity), 3)}
    t = time.process_time()
    M = bbuild(ps, arm="mech", x_layout=xl, seed=0)
    for e in ep.train_events:
        M.observe(e["x"], e["y"])
    out["mech"] = round(float(np.mean([score("regression", M.predict(c.splits["dev_anchor"][0]), c.splits["dev_anchor"][1])
                                         for c in ep.capabilities if c.learned_at is not None])), 3)
    out["bayes_routing_acc"] = pv["bayes_routing_acc"]
    print(json.dumps(out), flush=True)

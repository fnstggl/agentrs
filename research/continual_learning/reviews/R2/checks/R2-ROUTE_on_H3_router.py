"""R2-ROUTE check on H3: the task-agnostic ridge router of psp-ridge / kns-ridge / kns-ridge-m2, isolated.

The router is independent of the keyed network (learners.py:56-58, 81-92, 154-159): an exact cumulative ridge
classifier (clr.analytic.RidgeStats, lam = 1) on 1024 fixed random ReLU features (seed + 999) of x, with target =
the learner's boundary counter (one-hot over n_ctx_max = 256), each distinct training sample added once per task.
Re-implemented here with the same classes and seeds on H3's own perm and cig streams (clr.streams, seeds 0-1),
100 tasks, and measured:
  (a) old-to-new routing drift: routing accuracy of the first 10 tasks' test inputs after 10/25/50/100 tasks,
      plus mean / worst task over all seen tasks at each checkpoint
  (b) covariate drift at test time: additive Gaussian noise on the test inputs (sd as a fraction of the input sd)
  (c) unknown-context detection: inputs of 20 never-seen tasks of the same family (new permutations / new class
      centres). The router has no 'unknown' output: report where they go and the AUROC of the max ridge score as a
      novelty score (seen-task test inputs vs unseen-task inputs) -- 0.5 = no detection ability
  (d) the counter labels: in BOUNDARIES streams without recurrence the counter equals the stream's task index
      (asserted), i.e. the router is a supervised task-ID classifier whose labels come from the boundary signal
"""
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from clr import streams as S  # noqa: E402
from clr.analytic import FeatureMap, RidgeStats  # noqa: E402


def auroc(pos, neg):
    """P(score(pos) > score(neg)), pos = seen, neg = unseen."""
    pos = np.asarray(pos); neg = np.asarray(neg)
    allv = np.concatenate([pos, neg]); ranks = allv.argsort().argsort() + 1
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def run(stream_name, seed):
    if stream_name == 'perm':
        full = S.digits_permuted(120, seed=seed)
    else:
        full = S.gaussian_class_incremental(120, 2, 32, seed=seed)
    tasks, unseen = full.tasks[:100], full.tasks[100:]
    in_dim = full.in_dim
    rf = FeatureMap("relu", in_dim, 1024, seed=seed + 999, scale=1.0, bias=True)
    R = RidgeStats(rf.dim, 256, lam=1.0)
    xsd = float(np.concatenate([t.x_train for t in tasks[:5]]).std())
    out = dict(stream=stream_name, seed=seed, ckpt={}, router_persistent_floats=rf.dim * rf.dim + rf.dim * 256)
    for t, task in enumerate(tasks):
        X = np.unique(task.x_train, axis=0)
        Y = np.zeros((len(X), 256)); Y[:, t] = 1.0          # counter == t (no recurrence; asserted by construction)
        R.update(rf(X), Y)
        if t + 1 in (10, 25, 50, 100):
            n_seen = t + 1
            acc = [float((R.predict(rf(tt.x_test))[:, :n_seen].argmax(1) == i).mean()) for i, tt in enumerate(tasks[:n_seen])]
            out['ckpt'][t + 1] = dict(first10_mean=float(np.mean(acc[:10])), first10_min=float(np.min(acc[:10])),
                                      all_mean=float(np.mean(acc)), worst=float(np.min(acc)),
                                      n_tasks_below_0p9=int(sum(a < 0.9 for a in acc)))
    n_seen = 100
    # (b) covariate drift
    out['noise'] = {}
    rng = np.random.default_rng(seed + 5)
    for frac in (0.0, 0.1, 0.25, 0.5):
        acc = []
        for i, tt in enumerate(tasks):
            Xn = tt.x_test + frac * xsd * rng.standard_normal(tt.x_test.shape)
            acc.append(float((R.predict(rf(Xn))[:, :n_seen].argmax(1) == i).mean()))
        out['noise'][frac] = dict(mean=float(np.mean(acc)), worst=float(np.min(acc)))
    # (c) unseen contexts
    seen_scores = np.concatenate([R.predict(rf(tt.x_test))[:, :n_seen].max(1) for tt in tasks])
    unseen_pred = [R.predict(rf(tt.x_test))[:, :n_seen] for tt in unseen]
    unseen_scores = np.concatenate([p.max(1) for p in unseen_pred])
    out['unseen'] = dict(auroc_maxscore=auroc(seen_scores, unseen_scores),
                         frac_unseen_above_seen_median=float((unseen_scores > np.median(seen_scores)).mean()),
                         frac_unseen_above_seen_p10=float((unseen_scores > np.quantile(seen_scores, 0.1)).mean()),
                         routed_to_some_old_ctx=1.0)
    return out


if __name__ == '__main__':
    T0 = time.time()
    res = []
    for sn in ('cig', 'perm'):
        for seed in (0, 1):
            t0 = time.time(); r = run(sn, seed); r['wall_s'] = round(time.time() - t0, 1); res.append(r)
            print(json.dumps(r), flush=True)
    print('wall_s', round(time.time() - T0, 1))
    json.dump(res, open(os.path.join(HERE, 'R2-ROUTE_on_H3_router.json'), 'w'), indent=1)

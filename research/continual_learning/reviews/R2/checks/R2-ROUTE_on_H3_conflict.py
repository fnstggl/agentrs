"""R2-ROUTE check on H3: keyed superposition + task-agnostic ridge router when contexts CONFLICT on the SAME inputs
(the case keys are motivated by, PROPOSAL Thm B2 consequence: "keys make conflicting tasks with the same input
subspace storable"), with recurrence, mixed-context batches, and a history-conditioned router as a diagnostic.

H3's own learner (proposals/H3/proto/learners.py, read-only import) with H3's stream configuration for digits
(2x256 ReLU, Adam lr 1e-3, batch 32, 2 epochs, float64), run through clr.core.run_stream exactly as exp_streams.py:
  kns-ridge-m2  : binary keys + exact projection of 2 probes/task + ridge router on x  (BOUNDARIES setting)
  kns-oracle-m2 : same learner, key = true task index at test (ORACLE; reported only as an upper bound)
  psp-ridge     : keys only + ridge router (BOUNDARIES)
Streams (sklearn digits, identical pixels in every task; only the LABEL MAP differs, i.e. contexts are
observationally identical on x):
  LP5   : 5 tasks, label maps pi_0 = identity, pi_1..pi_4 random permutations of the 10 classes
  ABCAB : 5 tasks with label maps A, B, C, A, B (change-and-return of conflicting contexts)
Measured: final ACC per task (end-to-end), routing accuracy (route == own context) and functional routing accuracy
(routed context has the same label map), and two diagnostics on the trained kns-ridge-m2 net:
  * history-conditioned router: given n labelled examples (x, y) of the current context (legitimate feedback), pick
    the key with the highest log-likelihood of those labels, then predict the test set with that key (n = 1, 2, 4, 8)
  * mixed-context batch: predict the concatenated, shuffled test sets of all tasks in ONE batch and compare with
    per-task prediction (per-example routing => should be identical up to batch-shape rounding)
Impossibility reference: for x-only routing, Bayes-optimal routing accuracy between contexts with identical x-law is
1 / (#distinct label maps among the candidates) on average; no router that sees x alone can do better.
"""
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import torch

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..")
sys.path.insert(0, os.path.join(ROOT, "proposals", "H3", "proto"))
sys.path.insert(0, os.path.join(ROOT, "src"))
from clr.core import BOUNDARIES, ORACLE, RunConfig, Stream, Task, run_stream  # noqa: E402
from learners import H3Learner  # noqa: E402


def make_stream(kind, seed):
    from sklearn.datasets import load_digits
    X, y = load_digits(return_X_y=True); X = X / 16.0
    r = np.random.default_rng(seed)
    order = r.permutation(len(X)); n_te = int(len(X) * 0.3); te, tr = order[:n_te], order[n_te:]
    maps = [np.arange(10)] + [r.permutation(10) for _ in range(4)]
    seq = [0, 1, 2, 3, 4] if kind == 'LP5' else [0, 1, 2, 0, 1]
    tasks = [Task(t, "classification", X[tr], maps[m][y[tr]], X[te], maps[m][y[te]], n_classes=10,
                  meta={"map": int(m)}) for t, m in enumerate(seq)]
    return Stream(f"{kind}-digits", tasks, 64, 10, "classification", meta={"seed": seed}), seq


def build(name, seed):
    common = dict(in_dim=64, out_dim=10, classification=True, seed=seed, lr=1e-3, hidden=(256, 256))
    if name == 'kns-ridge-m2':
        return H3Learner(name=name, protect="exact", protect_set=2, key_kind="binary", router="ridge", **common), BOUNDARIES
    if name == 'kns-oracle-m2':
        return H3Learner(name=name, protect="exact", protect_set=2, key_kind="binary", router="oracle", **common), ORACLE
    if name == 'psp-ridge':
        return H3Learner(name=name, key_kind="binary", router="ridge", **common), BOUNDARIES
    raise ValueError(name)


def history_router(L, task, n, rng, trials=20):
    """choose key by log-likelihood of n labelled examples of the current context; returns mean test accuracy."""
    accs, picks = [], []
    n_ctx = L.cur_ctx
    for _ in range(trials):
        idx = rng.choice(len(task.x_train), n, replace=False)
        xs, ys = task.x_train[idx], task.y_train[idx]
        ll = []
        with torch.no_grad():
            for c in range(n_ctx):
                o = L.net.forward(xs, c)
                ll.append(float(torch.log_softmax(o, 1)[torch.arange(n), torch.as_tensor(ys)].sum()))
        c = int(np.argmax(ll)); picks.append(c)
        with torch.no_grad():
            pred = L.net.forward(task.x_test, c).numpy().argmax(1)
        accs.append(float((pred == task.y_test).mean()))
    return float(np.mean(accs)), picks


def main():
    out = []
    t00 = time.time()
    for kind in ('LP5', 'ABCAB'):
        for seed in (0, 1):
            stream, seq = make_stream(kind, seed)
            for name in ('kns-oracle-m2', 'kns-ridge-m2', 'psp-ridge'):
                t0 = time.time()
                L, setting = build(name, seed)
                cfg = RunConfig(seed=seed, eval_every=5, curve_points=2, max_eval=0, epochs=2, batch_size=32)
                r = run_stream(L, stream, setting, cfg)
                final = r.R[-1].tolist()
                rec = dict(stream=kind, seed=seed, learner=name, seq=seq, final_acc=final,
                           ACC=float(np.mean(final)), just_trained=[c[-1] for c in r.curves],
                           wall_s=round(time.time() - t0, 1))
                if name != 'kns-oracle-m2':
                    routes = [L.route(t.x_test) for t in stream.tasks]
                    rec['route_acc_own_ctx'] = [float((rt == i).mean()) for i, rt in enumerate(routes)]
                    rec['route_acc_functional'] = [float((np.array(seq)[rt] == seq[i]).mean())
                                                   for i, rt in enumerate(routes)]
                    rec['route_hist'] = [np.bincount(rt, minlength=len(seq)).tolist() for rt in routes]
                if name == 'kns-ridge-m2':
                    hr = np.random.default_rng(77 + seed)
                    rec['history_router'] = {}
                    for n in (1, 2, 4, 8):
                        accs, fa = [], []
                        for i, t in enumerate(stream.tasks):
                            a, picks = history_router(L, t, n, hr)
                            accs.append(a); fa.append(float(np.mean([seq[c] == seq[i] for c in picks])))
                        rec['history_router'][n] = dict(ACC=float(np.mean(accs)), functional_route_acc=float(np.mean(fa)))
                    # mixed-context batch vs per-task prediction
                    Xall = np.concatenate([t.x_test for t in stream.tasks])
                    perm = np.random.default_rng(5).permutation(len(Xall))
                    mixed = L.predict(Xall[perm]); sep = np.concatenate([L.predict(t.x_test) for t in stream.tasks])[perm]
                    rec['mixed_batch_max_abs_diff'] = float(np.abs(mixed - sep).max())
                    rec['mixed_batch_argmax_equal_frac'] = float((mixed.argmax(1) == sep.argmax(1)).mean())
                    single = np.concatenate([L.predict(Xall[perm][i:i + 1]) for i in range(200)])
                    rec['single_example_max_abs_diff_first200'] = float(np.abs(single - mixed[:200]).max())
                out.append(rec)
                print(json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, list) and v and isinstance(v[0], float)
                                      else v) for k, v in rec.items() if k not in ('route_hist',)}), flush=True)
    print('wall_s', round(time.time() - t00, 1))
    json.dump(out, open(os.path.join(HERE, 'R2-ROUTE_on_H3_conflict.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()

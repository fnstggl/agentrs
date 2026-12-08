"""Shared evaluation loop and continual-learning metrics (R[t, i] = error on task i after training
through task t; error = MSE against the noiseless target, so 0 is the floor)."""
import json
import os
import time

import numpy as np


def eval_all(predict, tasks):
    Xall = np.concatenate([t["Xte"] for t in tasks])
    pred = predict(Xall)
    out, o = [], 0
    for t in tasks:
        n = len(t["fte"])
        out.append(float(np.mean((pred[o:o + n] - t["fte"]) ** 2)))
        o += n
    return out


def run_stream(learner, tasks, after_task=None, eval_every=1):
    """Train task by task; evaluate on ALL tasks (incl. future ones -> forward transfer) after each."""
    T = len(tasks)
    R = np.full((T, T), np.nan)
    t0 = time.time()
    for t, task in enumerate(tasks):
        learner.train_task(task["Xtr"], task["ytr"])
        if after_task is not None:
            after_task(t)
        if (t + 1) % eval_every == 0 or t == T - 1:
            R[t] = eval_all(learner.predict, tasks)
    return R, time.time() - t0


def metrics(R, yvar):
    """R rows may be NaN when not evaluated; uses only evaluated rows."""
    T = R.shape[0]
    rows = [t for t in range(T) if not np.isnan(R[t, 0])]
    last = rows[-1]
    final = R[last]
    diag = np.array([R[i, i] if not np.isnan(R[i, i]) else np.nan for i in range(T)])
    forg = []
    for i in range(T):
        seen = [R[t, i] for t in rows if t >= i]
        forg.append(final[i] - min(seen) if seen else np.nan)
    forg = np.array(forg)
    out = {
        "final_mse_mean": float(np.mean(final)),
        "final_mse_worst": float(np.max(final)),
        "final_nmse_mean": float(np.mean(final) / yvar),
        "just_learned_mse_mean": float(np.nanmean(diag)),
        "forgetting_mean": float(np.nanmean(forg)),
        "forgetting_max": float(np.nanmax(forg)),
        "bwt_mean": float(np.nanmean(diag - final)),  # >0: later learning improved old tasks
    }
    # forward transfer: error on task i *before* training on it vs. the untrained learner's error on it
    if not np.isnan(R[0, 0]):
        pre = [R[i - 1, i] for i in range(1, T) if not np.isnan(R[i - 1, 0])]
        out["zero_shot_mse_mean"] = float(np.mean(pre)) if pre else None
    return out


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=conv)

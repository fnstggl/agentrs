"""Representation diagnostic (spec section 10, "test whether relevant environmental variables are recoverable"):
can the episode's decision-relevant *belief state* be read linearly from a representation?

Belief variables (all derived from what the agent has seen in the episode so far; evaluation only):
  installed[c] (8), variant v of component c known to be incompatible (24), documentation of c read (8),
  acceptance reading k-of-2 >= 1 (1).
Representations compared on the same decisions (collected by ornith_servicelab.py):
  * Ornith's last-prompt-token hidden state at each stored layer (objective + whole history in context);
  * the Path B / N1 per-step input: Ornith's 12288-d embedding of the latest observation text only (``full``) and its
    128-d PCA (``pca``) — these cannot contain history by construction; the gap is what memory must supply.
Linear probes (logistic regression, torch, L2), trained on training worlds and scored on held-out worlds, balanced
accuracy per variable (variables constant in the test split are skipped).

usage: probe_belief.py COLLECT_DIR OUT.json
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from cam_numerical import HOME  # noqa: E402
from cam_numerical.reps import TextIndex  # noqa: E402
from cam_reuse.envs.servicelab import ServiceLabTask, FEATURES  # noqa: E402
import lc_env  # type: ignore  # noqa: E402


def belief_rows(D):
    """Replay every episode with its recorded actions; the belief before each decision."""
    names = lc_env.NAMES
    allv = [(c, v) for c in names for v in lc_env.VARIANTS[c]]
    B, obs_text = [], []
    order = np.lexsort((D["t"], D["episode"], D["src"]))
    out_idx = np.empty(len(order), dtype=np.int64)
    k = 0
    i = 0
    while i < len(order):
        j = i
        ep = (D["src"][order[i]], D["episode"][order[i]])
        while j < len(order) and (D["src"][order[j]], D["episode"][order[j]]) == ep:
            j += 1
        idxs = order[i:j]
        task = ServiceLabTask(int(D["world"][idxs[0]]), FEATURES[int(D["feature"][idxs[0]])], 20)
        cands = task.candidates()
        installed, bad, read, reading = set(), set(), set(), 0
        obs = task.initial_obs()
        for n in idxs:
            b = [c in installed for c in names] + [cv in bad for cv in allv] + [c in read for c in names] + [reading >= 1]
            B.append(b)
            obs_text.append(obs)
            out_idx[k] = n
            k += 1
            cand = cands[int(D["action"][n])]
            r = task.step(cand)
            c = cand.args["component"]
            if cand.op == "inspect":
                read.add(c)
            elif "health check passed" in r.obs:
                installed.add(c)
            elif "incompatible" in r.obs:
                bad.add((c, cand.args["variant"]))
            if "tests pass" in r.obs:
                reading = int(r.obs.split("acceptance check")[1].split(": ")[1].split(" of")[0])
            obs = r.obs
        i = j
    return np.array(B, dtype=np.float32), obs_text, out_idx


def probe(X, Y, tr, te, epochs=300, wd=1e-3):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X = torch.from_numpy(X).float().to(dev)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-5
    X = (X - mu) / sd
    Y = torch.from_numpy(Y).to(dev)
    W = torch.zeros(X.shape[1], Y.shape[1], device=dev, requires_grad=True)
    b = torch.zeros(Y.shape[1], device=dev, requires_grad=True)
    pos = Y[tr].mean(0).clamp(1e-3, 1 - 1e-3)
    wpos = (0.5 / pos)
    wneg = (0.5 / (1 - pos))
    opt = torch.optim.Adam([W, b], lr=1e-2)
    trt = torch.from_numpy(tr).to(dev)
    for _ in range(epochs):
        logit = X[trt] @ W + b
        y = Y[trt]
        loss = -(wpos * y * torch.nn.functional.logsigmoid(logit) + wneg * (1 - y) * torch.nn.functional.logsigmoid(-logit)).mean()
        loss = loss + wd * (W ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        p = (X[torch.from_numpy(te).to(dev)] @ W + b) > 0
        y = Y[torch.from_numpy(te).to(dev)] > 0.5
        accs = []
        for v in range(Y.shape[1]):
            if y[:, v].all() or (~y[:, v]).all():
                continue
            tpr = (p[:, v] & y[:, v]).float().sum() / y[:, v].float().sum()
            tnr = (~p[:, v] & ~y[:, v]).float().sum() / (~y[:, v]).float().sum()
            accs.append(float((tpr + tnr) / 2))
    return float(np.mean(accs)), len(accs)


def main() -> None:
    src, out = sys.argv[1], sys.argv[2]
    parts = [dict(np.load(f)) | {"src": None} for f in sorted(glob.glob(str(Path(src) / "shard_*.npz")))]
    for k_, p in enumerate(parts):
        p["src"] = np.full(len(p["action"]), k_ // 10 ** 6)
    D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    Y, obs_text, idx = belief_rows(D)
    groups = {"installed": slice(0, 8), "variant_known_bad": slice(8, 32), "doc_read": slice(32, 40),
              "reading>=1": slice(40, 41)}
    worlds = D["world"][idx]
    uw = np.unique(worlds)
    rng = np.random.default_rng(0)
    test_w = set(rng.choice(uw, max(1, len(uw) // 5), replace=False).tolist())
    te = np.where([w in test_w for w in worlds])[0]
    tr = np.where([w not in test_w for w in worlds])[0]
    reps = {f"ornith_ctx_L{l}": D["hidden"][idx][:, i].astype(np.float32) for i, l in enumerate([12, 20, 28, 32])}
    tidx = TextIndex(HOME / "data" / "reps_v2" / "none.npz")
    rows = np.array([tidx(t) for t in obs_text])
    for name in ("full", "pca"):
        reps[f"latest_obs_{name}"] = np.asarray(np.load(HOME / "data" / "reps_v2" / f"{name}.npz", allow_pickle=True)["obs"],
                                                np.float32)[rows]
    res = {"n_decisions": int(len(idx)), "n_test": int(len(te)), "test_worlds": sorted(int(w) for w in test_w)}
    for rname, X in reps.items():
        res[rname] = {}
        for g, sl in groups.items():
            acc, nv = probe(X, Y[:, sl], tr, te)
            res[rname][g] = round(acc, 3)
        print(rname, res[rname], flush=True)
    Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

"""N5 - train the numerical critic on Ornith's contextual states from collected real experience, and diagnose it.

Targets: Monte Carlo discounted returns (gamma 0.9) of the executed actions. Split by world (validation worlds never
seen in training). Diagnostics on validation worlds (the oracle mask is used ONLY here, never for training):
  * value fit: MSE of Q(s, a_taken) vs the realised return, against a constant predictor;
  * preference accuracy: per state with both oracle-good and other candidates, AUC of the ranking of good vs other
    candidates, for the critic's Q, for Ornith's prior log p_O, and for their combination at several beta;
  * top-1: share of states where the argmax is an oracle-good action (critic / prior / combination).

usage: train_ornith_critic.py --data COLLECT_DIR [--data DIR2 ...] --out CRITIC_DIR
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from cam_numerical.ornith_critic import OrnithCritic, act_table, save_critic  # noqa: E402

GAMMA = 0.9


def load(dirs):
    parts = []
    for d in dirs:
        for f in sorted(glob.glob(str(Path(d) / "shard_*.npz"))):
            z = np.load(f)
            parts.append({k: z[k] for k in z.files} | {"src": np.full(len(z["action"]), len(parts))})
    D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    # episode key unique across shards / dirs
    D["ep_key"] = np.array([f"{s}-{e}" for s, e in zip(D["src"] // 10 ** 6, D["episode"])])
    return D


def mc_returns(D):
    G = np.zeros(len(D["reward"]), np.float32)
    keys = D["ep_key"]
    i = len(G) - 1
    nxt = 0.0
    for i in range(len(G) - 1, -1, -1):
        if i == len(G) - 1 or keys[i + 1] != keys[i]:
            nxt = 0.0
        nxt = D["reward"][i] + GAMMA * nxt
        G[i] = nxt
    return G


def auc(scores, good):
    """AUC of good vs not-good for one state (ties count half)."""
    pos, neg = scores[good], scores[~good]
    if len(pos) == 0 or len(neg) == 0:
        return None
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    D = load(a.data)
    D["G"] = mc_returns(D)
    worlds = np.unique(D["world"])
    rng = np.random.default_rng(a.seed)
    val_w = set(rng.choice(worlds, max(1, int(len(worlds) * a.val_frac)), replace=False).tolist())
    va = np.array([w in val_w for w in D["world"]])
    tr = ~va
    N, L, Dm = D["hidden"].shape
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    H = torch.from_numpy(D["hidden"]).to(dev)                 # fp16 on device
    A = torch.from_numpy(D["action"].astype(np.int64)).to(dev)
    G = torch.from_numpy(D["G"]).to(dev)
    model = OrnithCritic(L, Dm, act_table()).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    tri, vai = np.where(tr)[0], np.where(va)[0]

    def val_mse():
        model.eval()
        with torch.no_grad():
            q = torch.cat([model(H[vai[i:i + 1024]].float()) for i in range(0, len(vai), 1024)])
            qa = q.gather(1, A[vai].unsqueeze(1)).squeeze(1)
            return float(((qa - G[vai]) ** 2).mean()), q.cpu().numpy()

    best, best_state, log = 1e9, None, []
    for ep in range(a.epochs):
        model.train()
        perm = rng.permutation(tri)
        tot = 0.0
        for i in range(0, len(perm), a.batch):
            b = torch.from_numpy(perm[i:i + a.batch]).to(dev)
            q = model(H[b].float())
            loss = ((q.gather(1, A[b].unsqueeze(1)).squeeze(1) - G[b]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
        vm, _ = val_mse()
        log.append({"epoch": ep, "train_mse": tot / len(tri), "val_mse": vm})
        if vm < best:
            best, best_state = vm, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    vm, Q = val_mse()
    const = float(((G[vai] - G[tri].mean()) ** 2).mean())
    # preference diagnostics (oracle mask: evaluation only)
    good = D["good"][vai]
    logp = D["logp"][vai]
    res = {"n_train": int(len(tri)), "n_val": int(len(vai)), "val_worlds": sorted(int(w) for w in val_w),
           "val_mse": vm, "val_mse_const": const, "log": log}
    prior = logp - np.logaddexp.reduce(logp, axis=1, keepdims=True)
    pO = np.exp(prior)
    adv = Q - (pO * Q).sum(1, keepdims=True)
    for name, S in [("critic_Q", Q), ("ornith_prior", prior)] + [(f"prior+{b}*A", prior + b * adv)
                                                                 for b in (1, 3, 10, 30)]:
        aucs = [auc(S[i], good[i]) for i in range(len(S))]
        aucs = [x for x in aucs if x is not None]
        top1 = [bool(good[i][S[i].argmax()]) for i in range(len(S)) if good[i].any()]
        res[name] = {"auc": float(np.mean(aucs)), "n_states": len(aucs), "top1_good": float(np.mean(top1))}
    print(json.dumps({k: v for k, v in res.items() if k != "log"}, indent=1))
    save_critic(model, out / "critic.pt", {"n_layers": L, "d_model": Dm, "d": 256, "hidden": 512,
                                           "data": a.data, "val_worlds": sorted(int(w) for w in val_w)})
    (out / "diagnostics.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

"""N5b - an action-conditioned consequence model on Ornith's contextual state (spec sections 6, 10):

    p(outcome | s, a) = softmax( MLP([z(h_s), k(e_a)]) ),   outcome in {doc, installed, already, dependency, incompatible}

trained on the real transitions collected by ornith_servicelab.py (only the executed action's outcome is a label).
Evaluation on held-out worlds, with *counterfactual* ground truth: for every evaluation state, the simulator is
re-run from that state with each of the 32 actions (evaluation only — never a training signal, never shown to a
learner), so we can measure whether predictions change correctly when the action changes, including the outcomes
that are knowable from the history ("already installed"; "dependency error" for a component whose listed
prerequisites are missing) and those that are not (which variant is compatible, before any attempt).

Arms on identical data: Ornith context (all stored layers) + action; latest-observation embedding (N1 `full`) +
action; action only. Metrics: log-loss and accuracy on the executed actions (held-out worlds), counterfactual
log-loss / accuracy over all 32 actions, and accuracy on the knowable subsets.

usage: train_consequence_model.py COLLECT_DIR OUT.json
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
from torch import nn  # noqa: E402

from cam_numerical import HOME  # noqa: E402
from cam_numerical.ornith_critic import act_table  # noqa: E402
from cam_numerical.reps import TextIndex  # noqa: E402
from cam_reuse.envs.servicelab import ServiceLabTask, FEATURES  # noqa: E402

CLASSES = ["doc", "installed", "already", "dependency", "incompatible"]


def outcome_class(op: str, obs: str) -> int:
    if op == "inspect":
        return 0
    if "health check passed" in obs:
        return 1
    if "already installed" in obs:
        return 2
    if "dependency error" in obs:
        return 3
    return 4


def replay(D):
    """Per decision: executed outcome, counterfactual outcomes of all 32 actions, knowable masks, latest obs text."""
    order = np.lexsort((D["t"], D["episode"], D["src"]))
    N = len(order)
    y = np.zeros(N, np.int64)
    cf = np.zeros((N, 32), np.int64)
    know_already = np.zeros((N, 32), bool)
    know_dep = np.zeros((N, 32), bool)
    obs_text = [None] * N
    pos = {}
    i = 0
    while i < N:
        j = i
        ep = (D["src"][order[i]], D["episode"][order[i]])
        while j < N and (D["src"][order[j]], D["episode"][order[j]]) == ep:
            j += 1
        idxs = order[i:j]
        w, f = int(D["world"][idxs[0]]), FEATURES[int(D["feature"][idxs[0]])]
        task = ServiceLabTask(w, f, 20)
        cands = task.candidates()
        hist = []
        obs = task.initial_obs()
        read = {}
        for n in idxs:
            # counterfactuals: a fresh task replayed to this state, then each action (evaluation-only oracle)
            for a, c in enumerate(cands):
                sim = ServiceLabTask(w, f, 20)
                for h in hist:
                    sim.step(cands[h])
                r = sim.step(c)
                cf[n, a] = outcome_class(c.op, r.obs)
                comp = c.args["component"]
                if c.op == "install":
                    know_already[n, a] = comp in task.ep.installed
                    if comp in read and comp not in task.ep.installed:
                        know_dep[n, a] = any(p not in task.ep.installed for p in read[comp])
            obs_text[n] = obs
            act = int(D["action"][n])
            r = task.step(cands[act])
            y[n] = outcome_class(cands[act].op, r.obs)
            if cands[act].op == "inspect":
                rest = r.obs.split(" documentation: ", 1)[1]
                read[cands[act].args["component"]] = rest[len("requires "):].split(" and ") \
                    if rest.startswith("requires ") else []
            hist.append(act)
            obs = r.obs
        i = j
    return y, cf, know_already, know_dep, obs_text


class Model(nn.Module):
    def __init__(self, d_state: int, acts: torch.Tensor, d: int = 256):
        super().__init__()
        self.has_state = d_state > 0
        if self.has_state:
            self.s = nn.Sequential(nn.LayerNorm(d_state), nn.Linear(d_state, 512), nn.GELU(), nn.Dropout(0.1),
                                   nn.Linear(512, d))
        self.register_buffer("acts", acts)
        self.a = nn.Sequential(nn.LayerNorm(acts.shape[1], elementwise_affine=False), nn.Linear(acts.shape[1], d),
                               nn.GELU(), nn.Linear(d, d))
        self.head = nn.Sequential(nn.Linear(2 * d if self.has_state else d, d), nn.GELU(), nn.Linear(d, len(CLASSES)))

    def forward(self, x, a_idx):            # x [B, d_state] (or None), a_idx [B, K] -> logits [B, K, C]
        ka = self.a(self.acts)[a_idx]        # [B, K, d]
        if self.has_state:
            zs = self.s(x).unsqueeze(1).expand(-1, a_idx.shape[1], -1)
            return self.head(torch.cat([zs, ka], -1))
        return self.head(ka)


def fit(X, y, A, tr, te, cf, ka, kd, epochs=60):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = Model(0 if X is None else X.shape[1], A.to(dev)).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-2)
    Xt = None if X is None else torch.from_numpy(X).float().to(dev)
    yt = torch.from_numpy(y).to(dev)
    at = torch.from_numpy(A_idx_exec).to(dev)
    rng = np.random.default_rng(0)
    # early stopping on 15 % of the training worlds (never the test worlds)
    tw = np.unique(D_worlds[tr])
    vw = set(rng.choice(tw, max(1, len(tw) * 15 // 100), replace=False).tolist())
    va = np.array([i for i in tr if D_worlds[i] in vw])
    tr2 = np.array([i for i in tr if D_worlds[i] not in vw])
    best, best_state = 1e9, None
    for _ in range(epochs):
        m.train()
        for b in np.array_split(rng.permutation(tr2), max(1, len(tr2) // 256)):
            bt = torch.from_numpy(b).to(dev)
            lg = m(None if Xt is None else Xt[bt], at[bt].unsqueeze(1))[:, 0]
            loss = nn.functional.cross_entropy(lg, yt[bt])
            opt.zero_grad()
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            vt = torch.from_numpy(va).to(dev)
            vl = float(nn.functional.cross_entropy(m(None if Xt is None else Xt[vt], at[vt].unsqueeze(1))[:, 0], yt[vt]))
        if vl < best:
            best, best_state = vl, {k: v.detach().clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_state)
    m.eval()
    with torch.no_grad():
        tt = torch.from_numpy(te).to(dev)
        all_a = torch.arange(32, device=dev).unsqueeze(0).expand(len(te), 32)
        lg_all = m(None if Xt is None else Xt[tt], all_a)                         # [n, 32, C]
        lp_all = lg_all.log_softmax(-1)
        cft = torch.from_numpy(cf[te]).to(dev)
        cf_ll = float(-lp_all.gather(-1, cft.unsqueeze(-1)).mean())
        pred = lg_all.argmax(-1)
        cf_acc = float((pred == cft).float().mean())
        ex = at[tt]
        ex_lp = lp_all[torch.arange(len(te), device=dev), ex]
        ex_ll = float(-ex_lp.gather(-1, yt[tt].unsqueeze(-1)).mean())
        kat, kdt = torch.from_numpy(ka[te]).to(dev), torch.from_numpy(kd[te]).to(dev)
        acc_already = float((pred[kat] == 2).float().mean()) if kat.any() else None
        acc_dep = float((pred[kdt] == 3).float().mean()) if kdt.any() else None
        # does the prediction vary with the action within a state? (share of states with >1 distinct predicted class)
        varies = float(((pred != pred[:, :1]).any(1)).float().mean())
    return {"executed_logloss": round(ex_ll, 4), "counterfactual_logloss": round(cf_ll, 4),
            "counterfactual_acc": round(cf_acc, 4), "knowable_already_acc": acc_already, "knowable_dependency_acc": acc_dep,
            "n_knowable_already": int(ka[te].sum()), "n_knowable_dependency": int(kd[te].sum()),
            "states_with_action_dependent_prediction": round(varies, 3)}


def main() -> None:
    global A_idx_exec, D_worlds
    src, out = sys.argv[1], sys.argv[2]
    parts = [dict(np.load(f)) for f in sorted(glob.glob(str(Path(src) / "shard_*.npz")))]
    for k_, p in enumerate(parts):
        p["src"] = np.zeros(len(p["action"]), np.int64)
    D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    y, cf, ka, kd, obs_text = replay(D)
    A_idx_exec = D["action"].astype(np.int64)
    worlds = D["world"]
    D_worlds = worlds
    uw = np.unique(worlds)
    rng = np.random.default_rng(0)
    test_w = set(rng.choice(uw, max(1, len(uw) // 5), replace=False).tolist())
    te = np.where([w in test_w for w in worlds])[0]
    tr = np.where([w not in test_w for w in worlds])[0]
    A = act_table()
    tidx = TextIndex(HOME / "data" / "reps_v2" / "none.npz")
    full_obs = np.asarray(np.load(HOME / "data" / "reps_v2" / "full.npz", allow_pickle=True)["obs"], np.float32)
    arms = {
        "ornith_context_all_layers+action": D["hidden"].reshape(len(y), -1).astype(np.float32),
        "ornith_context_L12+action": D["hidden"][:, 0].astype(np.float32),
        "latest_obs_full+action": full_obs[np.array([tidx(t) for t in obs_text])],
        "action_only": None,
    }
    res = {"n": int(len(y)), "n_test": int(len(te)), "class_freq_test_counterfactual":
           {c: round(float((cf[te] == i).mean()), 3) for i, c in enumerate(CLASSES)}}
    for name, X in arms.items():
        res[name] = fit(X, y, A, tr, te, cf, ka, kd)
        print(name, res[name], flush=True)
    Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

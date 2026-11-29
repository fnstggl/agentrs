"""XA: can the existing architecture learn goal-relevant action values from workshop experience, and through which
pathway? Full-size Ornith-based CAM (Ornith embeddings, the 50m core and heads from live attempt 5's ckpt_00000064),
CPU. Training data: the world-0 workshop runs (runs7 B_s0 / Cr2_s0, runs10 B_s0); measured on a held-out world-0 run
(same hidden mechanics: knowledge can live in the weights) and on worlds 1 and 2 (other mechanics: only the
history of the objective can tell). Target: the declared goal-relevant consequence, the units an executed run
produced (realised, environment-reported; the oracle is used only to score).

Arms (each scored by within-decision pairwise accuracy / Spearman of the predicted units among the offered runs
against the oracle's expected units, on the runs the station's cooldown would accept):
  wm        the agent's frequent providers (world model + fast prior + content + consequence) trained on the runs,
            core and heads; the world model's predicted units on z (network alone, fast layer at its prior)
  z_lin     the core frozen; a Poisson read-out of z (decision latent) trained on the units
  a_lin     the core frozen; a Poisson read-out of the action encoding e_a only (an action-identity prior)
  r_event   the core frozen; EU's action-conditioned history readout (nn/readout.py) with values="event" (kind,
            exact quantities, time gap of the matched items) + e_a, Poisson read-out trained on the units
  r_kind    the same readout with values="kind" (the configured consequence head's values: kind + age only)
  r_event with the window history-free (goal + tools) / shuffled: controls

    python xa_learn.py --out docs/evidence/XA/learn.json
"""
from __future__ import annotations

import argparse
import dataclasses as dc
import json
import math
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, os.path.dirname(__file__))
import xa_model as M  # noqa: E402
from xa_analyse import ws_labels  # noqa: E402
from xa_common import boot_mean, rank_summary  # noqa: E402

TRAIN = ("ws_runs7_B_s0", "ws_runs7_Cr2_s0", "ws_runs10_B_s0")
TEST = {"w0_heldout": ("ws_runs10_Cr2_s0",), "w1": ("ws_runs7_B_s1", "ws_runs7_Cr2_s1"),
        "w2": ("ws_runs7_B_s2", "ws_runs7_Cr2_s2")}
UNITS = "workshop.units.from.{action}"


def units_label(r):
    if r.decision.chosen.operation != "workshop.run" or str(r.result.status) not in ("ok", "failed"):
        return None
    for o in r.result.observations:
        for q in o.quantities:
            if q.name == "workshop.units":
                return float(q.value)
    return 0.0


@torch.no_grad()
def precompute(model, store, r, cond):
    from cam_live.nn.readout import window_inputs
    ctx = M.condition(store.items(r.context_item_refs, missing_ok=True), cond)
    tok = model.tokenize([ctx])
    co = model.core_forward(tok, None)
    acts = [c.action for c in r.decision.candidates]
    e_a, _ = model.encode_actions([acts])
    e_g = model.encode_goals([r.goal_text])
    z = model.decision_latent(co.b, e_a, e_g)
    now = torch.tensor([float(r.decision.ts)], dtype=torch.float64)
    w = window_inputs(model, tok, now)
    c_a, _ = model.action_content([acts])
    return {"exp_id": r.exp_id, "e_a": e_a[0], "z": z[0], "c_a": c_a[0], "h": co.h[0], "c": w["c"][0], "x": w["x"][0],
            "pad": w["pad"][0], "dt": w["dt"][0], "kind": w["kind_ids"][0] if w["kind_ids"] is not None else None,
            "chosen": int(r.decision.chosen_index), "y": units_label(r), "n": len(acts)}


class Probe(nn.Module):
    def __init__(self, d, src, values="event", seed=0):
        super().__init__()
        from cam_live.nn.readout import ActionHistoryReadout
        torch.manual_seed(seed)
        self.src = src
        self.ro = ActionHistoryReadout(d, 8, 8, 4.0, sim_max=64.0, recency_max=2.0, values=values) \
            if src.startswith("r_") else None
        self.na, self.nr = nn.LayerNorm(d), nn.LayerNorm(d)
        self.lin = nn.Linear(d * (2 if self.ro is not None else 1), 1)
        nn.init.normal_(self.lin.weight, std=0.01)
        nn.init.constant_(self.lin.bias, math.log(2.0))

    def forward(self, p, idx=None):
        if self.src == "z_lin":
            x = self.na(p["z"])
        elif self.src == "a_lin":
            x = self.na(p["e_a"])
        else:
            kind = p["kind"][None] if p["kind"] is not None else None
            r = self.ro(p["c_a"][None], p["e_a"][None], p["c"][None], p["h"][None], p["x"][None], p["pad"][None],
                        p["dt"][None], kind)[0]
            x = torch.cat([self.na(p["e_a"]), self.nr(r)], -1)
        out = self.lin(x)[:, 0]
        return out if idx is None else out[idx]


def train_probe(src, values, tr, epochs=40, lr=2e-3, seed=0):
    d = tr[0]["e_a"].shape[-1]
    m = Probe(d, src, values, seed)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-2)
    data = [p for p in tr if p["y"] is not None]
    rng = random.Random(seed)
    for ep in range(epochs):
        rng.shuffle(data)
        for i in range(0, len(data), 16):
            opt.zero_grad()
            loss = 0.0
            for p in data[i:i + 16]:
                lr_ = m(p, p["chosen"])
                loss = loss + (torch.exp(lr_) - p["y"] * lr_)
            (loss / len(data[i:i + 16])).backward()
            opt.step()
    m.eval()
    return m


def score(pred_fn, feats, labels):
    """Ranking among the offered runs the cooldown would accept (oracle > 0 or a run with expected 0 not in
    cooldown is indistinguishable here: pairs need different oracle values anyway)."""
    per = []
    for p in feats:
        lab = labels.get(p["exp_id"])
        if lab is None or len(lab["oracle"]) != p["n"]:
            continue
        runs = [j for j, r in enumerate(lab["is_run"]) if r and lab["oracle"][j] > 0]
        if len(runs) < 2:
            continue
        v = pred_fn(p)
        per.append(([float(v[j]) for j in runs], [lab["oracle"][j] for j in runs]))
    return rank_summary(per)


def baseline_scores(feats, labels, key):
    per = []
    for p in feats:
        lab = labels.get(p["exp_id"])
        if lab is None or len(lab["oracle"]) != p["n"]:
            continue
        runs = [j for j, r in enumerate(lab["is_run"]) if r and lab["oracle"][j] > 0]
        if len(runs) >= 2:
            per.append(([lab[key][j] for j in runs], [lab["oracle"][j] for j in runs]))
    return rank_summary(per)


def wm_arm(cfg, cache, epochs, stores, recs):
    """The agent's frequent providers trained on the world-0 runs, from ck64's weights (as eu_replay.run_arm)."""
    from cam_live.learning_api import encode_decisions
    from cam_live.nn.api import GROUP_EXPERIENTIAL, GROUP_HEADS
    from cam_live.predict.consequence import ConsequenceConfig, ConsequenceLoss
    from cam_live.predict.providers import FastPriorLoss, WorldModelLoss
    from cam_live.predict.content import ContentLoss
    model, heads, head, rep = M.build_model(cfg, M.WEIGHTS["ck64"], cache)
    model.train()
    ccfg = dc.replace(ConsequenceConfig.from_cfg(cfg), enabled=True)
    provs = [WorldModelLoss(heads), FastPriorLoss(heads), ContentLoss(heads), ConsequenceLoss(heads, ccfg)]
    groups = model.param_groups()
    pe = [p for p in groups[GROUP_EXPERIENTIAL] if p.requires_grad]
    ph = [p for p in groups[GROUP_HEADS] if p.requires_grad]
    o = cfg.optim
    opt = torch.optim.AdamW([{"params": pe, "lr": o.lr_experiential}, {"params": ph, "lr": o.lr_heads}], weight_decay=0.0)
    tr = [(n, r) for n in TRAIN for r in recs[n]]
    rng = random.Random(0)
    log = []
    for ep in range(epochs):
        rng.shuffle(tr)
        by = defaultdict(list)
        for n, r in tr:
            by[n].append(r)
        batches = [(n, rs[i:i + 16]) for n, rs in by.items() for i in range(0, len(rs), 16)]
        rng.shuffle(batches)
        tot = defaultdict(float)
        for n, chunk in batches:
            batch = encode_decisions(model, stores[n], chunk, with_next=True)
            opt.zero_grad(set_to_none=True)
            total = None
            for p in provs:
                l, _ = p.loss(model, batch, stores[n])
                if l is None:
                    continue
                tot[p.name] += float(l.detach())
                total = p.weight * l if total is None else total + p.weight * l
            if total is None:
                continue
            total.backward()
            torch.nn.utils.clip_grad_norm_(pe, 1.0)
            torch.nn.utils.clip_grad_norm_(ph, 1.0)
            opt.step()
        log.append({k: v / max(1, len(batches)) for k, v in tot.items()})
        print("wm epoch", ep + 1, {k: round(v, 3) for k, v in log[-1].items()}, flush=True)
    model.eval()
    return model, heads, head, log


WORLDS = {0: ("ws_runs7_B_s0", "ws_runs7_Cr2_s0", "ws_runs10_B_s0", "ws_runs10_Cr2_s0"),
          1: ("ws_runs7_B_s1", "ws_runs7_Cr2_s1"), 2: ("ws_runs7_B_s2", "ws_runs7_Cr2_s2")}


def rotation_main(a, feats, labels, res):
    """Train on two worlds' runs, score on the third world (other hidden mechanics)."""
    specs = [("a_lin", "event", "full"), ("z_lin", "event", "full"), ("r_kind", "kind", "full"),
             ("r_event", "event", "full"), ("r_event", "event", "free"), ("r_event", "event", "shuf")]
    res["rotation"] = {}
    for src, values, cond in specs:
        if cond not in feats:
            continue
        name = f"{src}:{cond}"
        out = defaultdict(list)
        for wt in WORLDS:
            tr = [p for w, ns in WORLDS.items() if w != wt for n in ns for p in feats[cond][n]]
            te = [p for n in WORLDS[wt] for p in feats[cond][n]]
            for seed in [int(s) for s in a.seeds.split(",")]:
                m = train_probe(src, values, tr, a.epochs, seed=seed)
                with torch.no_grad():
                    out[f"w{wt}"].append(score(lambda p: m(p).numpy(), te, labels))
        res["rotation"][name] = out
        print("rot", name, {g: round(float(np.mean([x["pairwise_acc_pooled"] for x in v])), 3) for g, v in out.items()},
              flush=True)
        json.dump(res, open(a.out, "w"), indent=1, default=float)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=M.X + "/emb_cache_xa2.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--wm-epochs", type=int, default=6)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--skip-wm", action="store_true")
    ap.add_argument("--precompute-only", default="", help="NAME[,NAME]: save the readout inputs of these runs and exit")
    ap.add_argument("--conds", default="full,free,shuf")
    ap.add_argument("--rotation", action="store_true", help="train on two worlds, test on the third")
    ap.add_argument("--wm-only", action="store_true", help="only the world-model arms")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from eu_replay import executed
    cfg = M.load_cfg()
    names = list(TRAIN) + [n for v in TEST.values() for n in v]
    stores = {n: M.open_store(M.store_path(n)) for n in names}
    recs = {n: [r for r in executed(sorted(stores[n].all(), key=lambda r: (r.decision.ts, r.exp_id)))
                if r.decision is not None and r.decision.candidates] for n in names}
    if os.environ.get("XA_SMOKE"):
        recs = {n: v[:int(os.environ["XA_SMOKE"])] for n, v in recs.items()}
    labels = {}
    for n in names:
        labels.update(ws_labels(n))
    res = {"train": TRAIN, "test": TEST, "arms": {}, "baselines": {}}
    model, heads, head, rep = M.build_model(cfg, M.WEIGHTS["ck64"], a.cache)
    t0 = time.time()
    feats = {}
    FD = M.X + "/learnfeats"
    os.makedirs(FD, exist_ok=True)
    if a.precompute_only:
        for n in a.precompute_only.split(","):
            for cond in a.conds.split(","):
                torch.save([precompute(model, stores[n], r, cond) for r in recs[n]], f"{FD}/{cond}__{n}.pt")
                print("precomputed", n, cond, round(time.time() - t0, 1), "s", flush=True)
        return
    for cond in a.conds.split(","):
        feats[cond] = {}
        for n in names:
            p = f"{FD}/{cond}__{n}.pt"
            feats[cond][n] = torch.load(p, weights_only=False) if os.path.exists(p) else \
                [precompute(model, stores[n], r, cond) for r in recs[n]]
        print("precomputed", cond, round(time.time() - t0, 1), "s", flush=True)
    if a.rotation:
        return rotation_main(a, feats, labels, res)
    for g, ns in TEST.items():
        te = [p for n in ns for p in feats["full"][n]]
        res["baselines"][g] = {k: baseline_scores(te, labels, k) for k in ("hist_life_cd",)}
        # in-objective counting with cooldown (the ceiling of an in-window learner)
        res["baselines"][g]["n_train_units"] = sum(1 for n in TRAIN for p in feats["full"][n] if p["y"] is not None)
    specs = [("a_lin", "event", "full"), ("z_lin", "event", "full"), ("r_kind", "kind", "full"),
             ("r_event", "event", "full"), ("r_event", "event", "free"), ("r_event", "event", "shuf")]
    for src, values, cond in ([] if a.wm_only else specs):
        name = f"{src}:{cond}"
        out = defaultdict(list)
        for seed in [int(s) for s in a.seeds.split(",")]:
            tr = [p for n in TRAIN for p in feats[cond][n]]
            m = train_probe(src, values, tr, a.epochs, seed=seed)
            with torch.no_grad():
                for g, ns in TEST.items():
                    te = [p for n in ns for p in feats[cond][n]]
                    out[g].append(score(lambda p: m(p).numpy(), te, labels))
                    # Poisson NLL of the realised units of the chosen runs (held out)
                    ys = [(float(m(p, p["chosen"])), p["y"]) for p in te if p["y"] is not None]
                    out[g + ":nll"].append(float(np.mean([math.exp(l) - y * l + math.lgamma(y + 1) for l, y in ys])))
        res["arms"][name] = {g: v for g, v in out.items()}
        print(name, {g: (round(np.mean([x["pairwise_acc_pooled"] for x in v]), 3) if not g.endswith("nll")
                         else round(np.mean(v), 3)) for g, v in out.items()}, round(time.time() - t0, 1), flush=True)
        json.dump(res, open(a.out, "w"), indent=1, default=float)
    print("baselines", {g: round(v["hist_life_cd"]["pairwise_acc_pooled"], 3) for g, v in res["baselines"].items()},
          flush=True)
    if not a.skip_wm:
        ps = M._pred_self(cfg)
        for tag, mdl in (("wm_ck64_untrained_on_ws", (model, heads, head)),):
            pass
        for label, (mm, hh, hd) in (("ck64", (model, heads, head)),):
            out = {}
            for g, ns in TEST.items():
                fl = []
                for n in ns:
                    for r in recs[n]:
                        f = M.record_feats(mm, hh, hd, stores[n], r, "full", ps)
                        f["n"] = len(f["wm"])
                        fl.append(f)
                out[g] = score(lambda f: np.array([w.get(UNITS, (0.0, 0.0))[0] for w in f["wm"]]), fl, labels)
            res["arms"]["wm:" + label] = out
            print("wm", label, {g: round(v["pairwise_acc_pooled"] or float("nan"), 3) for g, v in out.items()}, flush=True)
        mm, hh, hd, log = wm_arm(cfg, a.cache, a.wm_epochs, stores, recs)
        out = {"log": log}
        for g, ns in TEST.items():
            fl = []
            for n in ns:
                for r in recs[n]:
                    f = M.record_feats(mm, hh, hd, stores[n], r, "full", ps)
                    f["n"] = len(f["wm"])
                    fl.append(f)
            out[g] = score(lambda f: np.array([w.get(UNITS, (0.0, 0.0))[0] for w in f["wm"]]), fl, labels)
            out[g + ":p_ok"] = score(lambda f: f["p_ok"].numpy(), fl, labels)
        res["arms"]["wm:trained_ws_w0"] = out
        print("wm trained", {g: (round(v["pairwise_acc_pooled"] or float("nan"), 3) if isinstance(v, dict) and "pairwise_acc_pooled" in v else None)
                             for g, v in out.items()}, flush=True)
    json.dump(res, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()

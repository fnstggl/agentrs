"""Separate what the learner sees from what scores its predictions and actions."""

import os, json, time
from pathlib import Path
import numpy as np
import torch
from learner import bayes, design
from train import load
from worlds import tensors, practice
from independent import independent
from plant import plant, rollout, oracle, do_nothing
from codec import codec, calibration_order

SHOT = (0, 1, 2, 4, 8)


def subset(x, ids):
    return x[torch.arange(len(x))[:, None], ids]


def linear(x, y, q):
    if not x.size(1):
        return torch.zeros_like(q[:, :, 0])
    A = x @ x.transpose(1, 2) + 0.13 * torch.eye(x.size(1))
    return (q @ (x.transpose(1, 2) @ torch.linalg.solve(A, y.unsqueeze(2)))).squeeze(2)


def predictor(model, ox, oy, s, v, q, a=0):
    if isinstance(model, str):
        if model == "linear":
            return dict(mu=linear(s, v, q))
        m, S = bayes(ox, oy, s, v, q, model)
        return dict(mu=m, design=design(S, a))
    return model(ox, oy, s, v, q, a)


@torch.inference_mode()
def episode(ep, model, policy="random", kind="laws", control=(), shots=SHOT, mask=None):
    ox, oy, x, y, q, t = tensors(ep)
    ids = torch.empty(len(x), 0, dtype=torch.long)
    keep = torch.ones_like(y, dtype=torch.bool)
    r = torch.arange(len(x))
    path = {}
    for k in range(max(shots) + 1):
        s, v = subset(x, ids), subset(y, ids)
        if mask == "shuffle":
            v = v.roll(1, 0)
        if policy == "random":
            # On structured orderings use an evaluator-supplied fixed permutation.
            choice = keep.float().argmax(1)
        if k not in shots and policy == "random":
            keep[r, choice] = False
            ids = torch.cat([ids, choice[:, None]], 1)
            continue
        a = x.size(1)
        result = predictor(model, ox, oy, s, v, torch.cat((x, q), 1), a)
        pred = result["mu"][:, a:]
        if policy != "random":
            value = result[policy]
            choice = value.masked_fill(~keep, -torch.inf).argmax(1)
        if k in shots:
            out = dict(mse=(pred - t).square().mean(1).numpy())
            if kind == "codec":
                select = pred.argmax(1)
                out["fraction"] = ((2 - t[r, select]) / 4).numpy()
                out["regret"] = ((t.max(1).values - t[r, select]) / 4).numpy()
            if kind == "plant" and k in control:

                def frozen(options):
                    return predictor(model, ox, oy, s, v, torch.as_tensor(options, dtype=x.dtype))[
                        "mu"
                    ].numpy()

                out["cost"] = rollout(ep[7], frozen)
            if "trust" in result:
                # Deployment labels scored only after choosing a prediction and probe.
                w = result["weights"]
                out["rho"] = (w * result["rho"]).sum(1).numpy()
                out["switch"] = w.argmax(1).numpy()
                better = (y - result["donor"][:, :a]).abs() < (y - result["reset"][:, :a]).abs()
                p = result["trust"][r, choice].sigmoid()
                out["brier"] = (p - better[r, choice].float()).square().numpy()
                out["reuse"] = p.numpy()
                out["actual"] = better[r, choice].float().numpy()
            out["choice"] = choice.numpy()
            path[k] = out
        keep[r, choice] = False
        ids = torch.cat([ids, choice[:, None]], 1)
    return path


def means(data, ii):
    return {
        k: {
            m: round(float(v[ii].mean()), 7)
            for m, v in row.items()
            if m not in ("choice", "switch")
        }
        for k, row in data.items()
    }


def bank(kind, seed, b):
    ep = dict(practice=practice, laws=independent, plant=plant, codec=codec)[kind](seed, b)
    if kind == "codec":
        ids = np.random.default_rng(seed + 912).random((b, 16)).argsort(1)
        r = np.arange(b)[:, None]
        ep = (*ep[:2], ep[2][r, ids], ep[3][r, ids], *ep[4:])
    return ep


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("--b", type=int, default=192)
    p.add_argument("--folder", default="/tmp/exp-practice")
    p.add_argument("--out", default="/tmp/results")
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    Path(a.out).mkdir(exist_ok=True, parents=True)
    rec = dict(seed=a.seed, n=a.b, training={}, domains={})
    methods = ["bayes", "transfer", "reset", "linear", "prior"]
    names = ["full", "once", "static", "blind", "absolute", "replay", "narrow", "wide"]
    nets = {}
    for arm in names:
        for step in ([0, 32, 128, 512, 2048] if arm == "full" else [2048]):
            if not (Path(a.folder) / f"{arm}-{a.seed}-{step}.pt").exists():
                if a.pilot:
                    continue
                if (arm in ("narrow", "wide") and a.seed != 11) or (a.seed > 13 and arm != "full"):
                    continue
                raise FileNotFoundError((arm, a.seed, step))
            tag = arm if step == 2048 else f"{arm}{step}"
            nets[tag], rec["training"][tag] = load(a.folder, arm, a.seed, step)
    if a.pilot:
        nets["pilot"] = nets[list(nets)[-1]]
    for j, name in enumerate(("practice", "laws", "plant", "codec")):
        evalseed = 700000 + a.seed * 100 + j
        ep = bank(name, evalseed, a.b)
        summary = rec["domains"][name] = dict(test_seed=evalseed)
        if name == "plant":
            summary.update(
                oracle=round(oracle(ep[7]).mean(), 7), idle=round(do_nothing(ep[7]).mean(), 7)
            )
        if name == "codec":
            order = calibration_order()
            r = np.arange(a.b)
            ids = np.argsort(
                np.argsort(np.random.default_rng(evalseed + 912).random((a.b, 16)), 1), 1
            )
            original_y = ep[3][r[:, None], ids]
            # Use the best observed pipeline among a fixed calibrated prefix.
            summary["calibrated"] = {}
            for k in SHOT:
                winner = order[original_y[:, order[:k]].argmax(1)] if k else order[0]
                summary["calibrated"][k] = round(float(((2 - ep[5][r, winner]) / 4).mean()), 7)
            summary["oracle"] = round(float(((2 - ep[5].max(1)) / 4).mean()), 7)
            summary["plain"] = round(float(((2 - ep[5][:, 0]) / 4).mean()), 7)
        for tag in methods + list(nets):
            model = nets.get(tag, tag)
            policies = ["random"]
            if tag in ["bayes", "reset", "full", "pilot"]:
                policies += ["design"]
            if tag in ["full", "pilot"]:
                policies += ["gain"]
            for policy in policies:
                label = tag if policy == "random" else tag + "_" + policy
                ctrl = (
                    SHOT if tag in ("full", "bayes", "linear", "reset", "pilot", "full0") else (2,)
                )
                start = time.process_time()
                data = episode(ep, model, policy, name, ctrl)
                row = summary[label] = means(data, slice(None))
                row["cpu"] = round(time.process_time() - start, 6)
                if (
                    tag in ("full", "bayes", "reset", "transfer", "full0", "pilot")
                    and policy == "random"
                ):
                    row["groups"] = {g: means(data, ep[6] == g) for g in np.unique(ep[6])}
                metric = dict(plant="cost", codec="fraction").get(name, "mse")
                print(
                    a.seed,
                    name,
                    label,
                    [round(row[k].get(metric, -1), 4) for k in SHOT],
                    flush=True,
                )
        if "full" in nets:
            data = episode(ep, nets["full"], "random", name, (2,), mask="shuffle")
            summary["full_shuffled"] = means(data, slice(None))
    Path(a.out, f"{a.seed}.json").write_text(json.dumps(rec, separators=(",", ":")))


if __name__ == "__main__":
    main()

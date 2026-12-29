"""One-pass stream training. The learner sees neither group IDs nor future outcomes."""

import argparse
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from worlds import practice, tensors
from learner import Investigator


def build(arm):
    return Investigator(
        loops=1 if arm == "once" else 3,
        blind=arm == "blind",
        static=arm == "static",
        width=128 if arm == "wide" else 64,
    )


def step(net, ep, n, kind):
    ox, oy, x, y, q, t = ep
    b = len(x)
    # Two randomized possible next experiments among the settings not yet used.
    a = 2
    probes = x[:, n : n + a]
    before = net(ox, oy, x[:, :n], y[:, :n], torch.cat((probes, q), 1), a)
    old = before["mu"][:, a:]
    # The two branches never see each other's outcomes.
    rep = lambda u: u.repeat_interleave(a, dim=0)
    nx = torch.cat((rep(x[:, :n]), probes.reshape(-1, 1, 8)), 1)
    ny = torch.cat((rep(y[:, :n]), y[:, n : n + a].reshape(-1, 1)), 1)
    after = net(rep(ox), rep(oy), nx, ny, rep(q))
    new = after["mu"].view(b, a, -1)
    e0 = (old - t).square().mean(1)
    e1 = (new - t[:, None]).square().mean(-1)
    gain = e0.detach()[:, None] - e1
    # A proper absolute loss at BOTH ends. Penalize missed improvements, never
    # differentiate gain through the starting prediction. Reward the better forecast.
    loss = 0.5 * (e0.mean() + e1.mean())
    if kind != "absolute":
        loss = loss + 0.22 * F.softplus(-gain / 0.08).mean() * 0.08
    # Score prospective reuse of the old predictor versus restarting from current data.
    truth = torch.cat((y[:, n : n + a], t), 1)
    better = ((truth - before["donor"]).abs() < (truth - before["reset"]).abs()).float()
    bce = F.binary_cross_entropy_with_logits(before["trust"], better)
    # Learn expected gain and the contrast between experiments evaluated on common questions.
    value = before["gain"]
    fits = F.smooth_l1_loss(value, gain.detach(), beta=0.15)
    contrast = F.smooth_l1_loss(value.diff(dim=1), gain.detach().diff(dim=1), beta=0.12)
    return loss + 0.08 * bce + 0.25 * (fits + contrast), [
        e0.mean().item(),
        gain.mean().item(),
        bce.item(),
    ]


def train(seed, kind, folder, steps=(32, 128, 512, 2048), batch=24):
    start = time.process_time()
    torch.manual_seed(seed)
    net = build(kind)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0013, weight_decay=0.01)
    root = Path(folder)
    root.mkdir(exist_ok=True, parents=True)
    stats = []
    support = 0
    for i in range(max(steps) + 1):
        if i in (0, *steps):
            seconds = time.process_time() - start
            torch.save(
                dict(
                    weights=net.state_dict(),
                    seed=seed,
                    kind=kind,
                    updates=i,
                    tasks=batch * i,
                    outcomes=support,
                    cpu=seconds,
                ),
                root / f"{kind}-{seed}-{i}.pt",
            )
            print(
                kind, seed, i, round(seconds, 2), np.mean(stats[-128:], 0) if i else "", flush=True
            )
        if i == max(steps):
            break
        if i == 1024 or i == 1792:
            opt.param_groups[0]["lr"] *= 0.4
        j = i % 32 if kind == "replay" else i
        n = int(np.random.default_rng(seed * 100000 + j).choice([0, 0, 1, 1, 2, 2, 3, 4, 5, 7]))
        ep = tensors(practice(10000000 + seed * 100000 + j, batch, narrow=kind == "narrow"))
        support += batch * (16 + n + 2 + 16)
        opt.zero_grad(set_to_none=True)
        loss, values = step(net, ep, n, kind)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        stats.append(values)


def load(folder, kind, seed, step):
    data = torch.load(Path(folder) / f"{kind}-{seed}-{step}.pt", weights_only=True)
    model = build(kind)
    model.load_state_dict(data.pop("weights"))
    return model.eval(), data


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("kind")
    p.add_argument("seed", type=int)
    p.add_argument("--folder", default="/tmp/exp-practice")
    p.add_argument("--steps", type=int, nargs="+", default=[32, 128, 512, 2048])
    a = p.parse_args()
    train(a.seed, a.kind, a.folder, a.steps)

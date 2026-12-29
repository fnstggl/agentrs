"""Does an agent learn when to investigate its own assumptions?"""

import argparse, json, time
from pathlib import Path
import numpy as np
from concepts import Archive, explore, grade, experience
from skills import grid, SYMBOLS, A


def complete(values):
    arch = Archive(*values.shape[1:])
    for v in values:
        arch.add(np.arange(len(v)), v)
    return arch


def stream(seed, b=64, rounds=48):
    """A slowly changing assignment of roles, hidden from the learner.

    Four paid tests followed by one fresh goal. A learner receives only the
    chosen deployment's binary reward, never the answer key or regime labels.
    """
    rng = np.random.default_rng(seed + 881200)
    arch = complete(SYMBOLS[grid(seed + 551000, 2)])
    tasks = grid(seed + 661100, b * rounds, True).reshape(rounds, b, A)
    # A fresh sequence per parallel run. No predictable boundary clock.
    flips = rng.random((rounds, b)) < 0.09
    flips[0] = rng.random(b) < 0.5
    regimes = flips.cumsum(0) % 2
    targets = np.where(regimes[:, :, None], tasks % 6 * 6 + tasks // 6, tasks)
    goals = rng.integers(0, A, (rounds, b))
    # No task-level probabilities or labels enter a method.
    table = {}
    r = np.arange(b)
    for controller in ("static", "wide", "diagnostic", "filter", "bandit"):
        prior = np.full((b, 3), 1 / 3)
        # Beta counts for accepting a confidence-guided exploitation decision
        # vs deliberately probing a disputed link. Discount stale outcomes.
        counts = np.ones((b, 2, 2))
        rs = np.random.default_rng(seed + 771290)
        scores = []
        for j, ids in enumerate(targets):
            policy = "diagnose" if controller in ("diagnostic", "filter") else "active"
            mode = "fixed" if controller == "static" else "revise"
            kwargs = dict(
                archive=arch,
                goals=SYMBOLS,
                response=SYMBOLS[ids],
                seed=seed * 100 + j,
                policy=policy,
                mode=mode,
                budgets=(4,),
            )
            if controller in ("filter", "bandit"):
                kwargs["prior"] = prior
            if controller == "bandit":
                # Only execute the policy sampled for this episode. Each
                # interaction, including a failure, updates its credit.
                choice = rs.beta(counts[:, :, 1], counts[:, :, 0]).argmax(1)
                action = np.empty((b, A), int)
                w = np.empty_like(prior)
                seen = np.zeros((b, A), bool)
                for arm, key in enumerate(["active", "diagnose"]):
                    ii = choice == arm
                    if ii.any():
                        kwargs.update(response=SYMBOLS[ids[ii]], prior=prior[ii], policy=key)
                        action[ii], seen[ii], w[ii], _ = explore(**kwargs)[4]
            else:
                action, seen, w, _ = explore(**kwargs)[4]
            goal = goals[j]
            reached = ids[r, action[r, goal]] == goal
            known = (seen & (ids == goal[:, None])).any(1)
            if controller == "bandit":
                counts = 1 + 0.95 * (counts - 1)
                counts[r, choice, reached.astype(int)] += 1
            if controller in ("filter", "bandit"):
                # Predict next keyboard roles with a bounded forgetting rate.
                prior = 0.84 * w + 0.16 * np.array([0.45, 0.45, 0.10])
            scores.append((reached, known, np.zeros(b) if j == 0 else flips[j]))
        success, known, change = np.stack(scores).transpose(1, 0, 2)
        avoid = ~known.astype(bool)
        table[controller] = dict(
            overall=success.mean(),
            novel=success[avoid].mean(),
            changed=success[change.astype(bool)].mean(),
            stable=success[~change.astype(bool)].mean(),
            early=success[:8].mean(),
            late=success[-8:].mean(),
        )
    return table


def test(seed, b):
    start = time.process_time()
    partial = experience(seed, b)
    full = experience(seed, b, steps=(2,), probes=36)
    flow = stream(seed, b=min(64, b))
    return dict(
        seed=seed, n=b, partial=partial, full=full, stream=flow, cpu=time.process_time() - start
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("--b", type=int, default=128)
    p.add_argument("--out", default="/tmp/continual")
    a = p.parse_args()
    out = test(a.seed, a.b)
    print(out["stream"], out["cpu"])
    Path(a.out).mkdir(exist_ok=True, parents=True)
    Path(a.out, f"{a.seed}.json").write_text(json.dumps(out, separators=(",", ":")))

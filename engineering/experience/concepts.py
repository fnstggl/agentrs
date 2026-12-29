"""Learn consequence classes from partial investigations of opaque commands.

Neither the alphabet, number of classes, action layout nor command map is
provided. The interface exposes a fixed set of buttons and binary sensors.
A fresh goal is a desired pattern of lights. No desired action is supplied.
"""

import numpy as np
from itertools import permutations


class Archive:
    def __init__(self, n, d):
        self.pairs = np.zeros((n, n), int)
        self.disagree = np.zeros((d, n, n), int)
        self.together = np.zeros((d, d), int)
        self.n = n

    def add(self, actions, observed):
        a = actions[:, None]
        self.pairs[a, actions] += 1
        self.disagree[:, a, actions] += (observed[:, None] != observed[None, :]).transpose(2, 0, 1)
        self.together += (observed.T @ observed).astype(int)

    def discover(self):
        # Identify categorical factors if the graph of never-coincident
        # sensors is a disjoint union of cliques. Otherwise keep individual bits.
        anti = self.together == 0
        np.fill_diagonal(anti, True)
        parts = []
        left = set(range(len(anti)))
        while left:
            i = min(left)
            cols = np.flatnonzero(anti[i])
            if len(cols) > 1 and (anti[cols] == anti[i]).all() and set(cols) <= left:
                parts.append(cols)
                left.difference_update(cols)
            else:
                parts.append(np.array([i]))
                left.remove(i)
        return [self.link(p) for p in parts], parts

    def link(self, cols):
        # For two command effects, a difference refutes equality. Repeated
        # agreement is evidence of equality, including transitive matches.
        blocked = self.disagree[cols].sum(0) > 0
        group = np.arange(self.n)
        i, j = np.where(np.triu((self.pairs >= 2) & ~blocked, 1))
        for a, b in zip(i, j):
            if group[a] != group[b] and not blocked[group == group[a]][:, group == group[b]].any():
                group[group == group[b]] = group[a]
        linked = group[:, None] == group[None, :]
        same = (self.pairs > 0) & ~blocked
        incompatible = (linked.astype(int) @ blocked @ linked) > 0
        prob = np.where(incompatible, 0.0, np.where(same, 0.5, 1 / max(2, len(cols))))
        return np.where(linked, 1.0, prob)


def conditional(L, values, actions, base):
    """Normalize the product of soft equality constraints on each candidate."""
    b, n, _ = values.shape
    logp = np.broadcast_to(np.log(base), (b, n, len(base))).copy()
    for k in range(actions.shape[1]):
        a = actions[:, k]
        z = values[np.arange(b), a]
        prob = L[a, :].clip(0.0005, 0.9995)[:, :, None]
        logp += np.log(np.where(z[:, None] > 0, prob, (1 - prob) / (len(base) - 1)))
    p = np.exp(logp - logp.max(2, keepdims=True))
    return p / p.sum(2, keepdims=True)


def explore(
    archive,
    goals,
    response,
    seed,
    policy="active",
    mode="revise",
    budgets=(0, 1, 2, 3, 4, 5, 8),
    prior=None,
):
    """Only chosen responses enter inference. Scoring uses all goals afterward."""
    links, parts = archive.discover()
    b, n, d = response.shape
    r = np.arange(b)
    ids = np.empty((b, 0), int)
    seen = np.zeros((b, n), bool)
    paid = np.zeros_like(response)
    lottery = np.random.default_rng(seed).random((b, n))
    # Competing mechanisms bind discovered action partitions to observed factors.
    # A reset hypothesis treats all actions as unrelated.
    bindings = [tuple(range(len(parts)))]
    if mode == "revise" and len(parts) <= 4:
        bindings = list(permutations(range(len(parts))))
    if mode != "fixed":
        bindings.append(None)
    logw = np.zeros((b, len(bindings)))
    logw[:, 0] = np.log(4.0)
    if prior is not None:
        logw = np.log(prior.clip(1e-8))
    cold = np.eye(n)
    choices = {}
    for k in range(max(budgets) + 1):
        pred = []
        for bind in bindings:
            outputs = np.zeros_like(response, dtype=float)
            for j, cols in enumerate(parts):
                dim = len(cols) if len(cols) > 1 else 2
                L = links[bind[j]] if bind is not None else np.where(cold, 1.0, 1 / dim)
                base = np.ones(dim) / dim
                ob = paid[:, :, cols]
                if len(cols) == 1:
                    ob = np.concatenate((ob, 1 - ob), 2)
                outputs[:, :, cols] = conditional(L, ob, ids, base)[:, :, : len(cols)]
            pred.append(outputs)
        logits = logw - logw.max(1, keepdims=True)
        weights = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        p = sum(weights[:, j, None, None] * v for j, v in enumerate(pred))
        p = p.clip(0.00001, 0.99999)
        if k in budgets:
            logp = np.log(p) @ goals.T
            for cols in parts:
                if len(cols) == 1:
                    logp += np.log(1 - p[:, :, cols]) @ (1 - goals[:, cols]).T
            answer = (logp + lottery[:, :, None] * 1e-8).argmax(1)
            choices[k] = (answer, seen.copy(), weights.copy(), p.copy())
        if k == max(budgets):
            break
        # Target uncertain consequences, with random tie breaking.
        entropy = -(p * np.log(p)).sum(-1)
        score = entropy if policy != "random" else np.zeros_like(entropy)
        if policy in ("diagnose", "adaptive"):
            # A probe that resolves a disputed binding can change the
            # interpretation of every other probe. Use Jensen-Shannon divergence.
            conditional_entropy = sum(
                weights[:, j, None] * (-(v * np.log(v.clip(1e-8))).sum(-1))
                for j, v in enumerate(pred)
            )
            info = (entropy - conditional_entropy).clip(0)
            score = entropy + np.log(n) * info
        a = np.where(seen, -np.inf, score + lottery * 1e-7).argmax(1)
        z = response[r, a]
        for j, v in enumerate(pred):
            forecast = v[r, a].clip(0.00001, 0.99999)
            logw[:, j] += (z * np.log(forecast)).sum(1)
            for cols in parts:
                if len(cols) == 1:
                    logw[:, j] += ((1 - z[:, cols]) * np.log(1 - forecast[:, cols])).sum(1)
        paid[r, a] = z
        ids = np.column_stack((ids, a))
        seen[r, a] = True
    return choices


def grade(log, ids, goal_count=None):
    r = np.arange(len(ids))[:, None]
    goals = np.arange(ids.shape[1] if goal_count is None else goal_count)
    stats = {}
    for k, (actions, seen, w, p) in log.items():
        known = np.zeros((len(ids), len(goals)), bool)
        np.logical_or.at(known, (r, ids), seen)
        solved = ids[r, actions] == goals
        stats[k] = dict(
            success=float(solved.mean()),
            novel=float(solved[~known].mean()),
            original=float(w[:, 0].mean()),
            reset=float(w[:, -1].mean()) if w.shape[1] > 1 else 0.0,
        )
    return stats


def experience(seed, b=256, steps=(4, 16, 64, 256, 1024), probes=4):
    from skills import grid, SYMBOLS, A

    history = grid(seed + 551000, max(steps))
    rng = np.random.default_rng(seed + 341000)
    targets = grid(seed + 771000, b, True)
    # Swap what the two fields control, or destroy both by recoding each keyboard.
    deploy = dict(
        aligned=targets,
        swapped=targets % 6 * 6 + targets // 6,
        recoded=rng.permuted(targets, axis=1),
    )
    trajectory = rng.random(history.shape).argsort(1)[:, :probes]
    arch = Archive(A, SYMBOLS.shape[1])
    results = {}
    for n, (plan, record) in enumerate(zip(trajectory, history), 1):
        arch.add(plan, SYMBOLS[record[plan]])
        if n not in steps:
            continue
        for domain, ids in deploy.items():
            for setting in (
                ["diagnose", "active", "random", "fixed"] if n == max(steps) else ["diagnose"]
            ):
                raw = explore(
                    arch,
                    SYMBOLS,
                    SYMBOLS[ids],
                    seed,
                    policy="active" if setting == "fixed" else setting,
                    mode="fixed" if setting == "fixed" else "revise",
                )
                results[f"{domain}_{setting}_{n}"] = grade(raw, ids)
    return results


if __name__ == "__main__":
    for name, rows in experience(21, b=96).items():
        print(name, [round(row["novel"], 3) for row in rows.values()], flush=True)

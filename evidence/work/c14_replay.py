"""Independent replay of the frozen C14 development traces. Run from evidence/.
No training, policy, generator, summary or grading module imports. NumPy for the
registered random tape, arithmetic and clustered bootstrap only.
"""
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from random import Random

import numpy as np

RAW = "d5abe143d92d8e7c9ff89ff805c6f5fd0838ed5354b8a7b067f7754b0f7165cd"
BLIND = ("exact", "fixed", "fitted", "nearest", "spread", "correlation", "double")
CORE = ("live", "reader", "buyer", "restart", "restored", "replay")
OTHERS = ("adaptive", "priority", "shuffled")
SEEDS = range(101, 109)
DRAW = np.random.default_rng(901).integers(8, size=(20000, 8))


def check(ok, what):
    if not ok:
        raise ValueError(what)


def board(seed, hidden=True):
    # Reconstruct random tape by handing each of three commissioning bits
    # to a pair of sockets, then randomly ordering the eight commissioning rows.
    rng = Random(seed)
    sockets = rng.sample(range(6), 6)
    groups = list(zip(sockets[::2], sockets[1::2]))
    rows = [sum(((k >> (i // 2)) & 1) << j for i, j in enumerate(sockets))
            for k in rng.sample(range(8), 8)]
    goal = rng.randrange(3)
    flip = [rng.randrange(2) for _ in groups][goal]
    for _ in groups:
        rng.randrange(2)  # Twin construction overwrites the goal driver.
    wires = rng.sample(range(6), 6) if hidden else list(range(6))
    target = rng.randrange(2)
    return groups, goal, flip, rows, wires, target


def play(world, side, row, mode="", cap=4, replacement=None, trees=None, common=None):
    pairs, goal, sign, initial, wires, target = world
    if isinstance(row, dict):
        success, fee, seq = (row[k] for k in ("quality", "fee", "seq"))
    else:
        success, fee, seq = row[:3]
    check(0 < len(seq) <= cap and (len(seq) == cap or seq.endswith("8")) and
          "8" not in seq[:-1] and set(seq) <= set("012345678"), "illegal sequence")
    cost = (5, 520 if mode == "high" else 30, 20) if mode != "free" else (0, 0, 0)
    check(fee == sum(cost[0] if k < "6" else {6: cost[1], 7: cost[2], 8: 0}[int(k)]
                     for k in seq), "fee")
    a, b = pairs[goal]

    def read(x, bit):
        return (x >> bit & 1) ^ sign

    driver = pairs[goal][side]
    labeled = {x: read(x, driver) for x in initial}
    association = {j for j in range(6) if len({(x >> j & 1) ^ y for x, y in labeled.items()}) == 1}
    check(association == ({driver} if mode == "solved" else {a, b}), "initial hypotheses")
    def moved_sockets():
        if mode != "joint":
            return changed
        active = set()
        for u, v in pairs:
            n = len(changed & {u, v})
            if n:
                active.update((u, v) if n == 1 else (u,))
        return active

    changed = set()
    used = set()
    for t, action in enumerate(map(int, seq)):
        if trees is not None:
            # Recover the winning rule from the reported splits, allowing any
            # tie broken by the recurrent network whose weights are absent.
            p, q = trees
            scores = {8: 0}
            if 6 not in used:
                moved = moved_sockets()
                if mode == "buyer":
                    moved = {wires[(j + 1) % 6] for j in used if j < 6}
                split = bool(moved & association and association - moved)
                scores[6] = q["high" if split else "low"] - cost[1] / 1000
                if t + 2 <= cap:
                    for j in set(range(6)) - used:
                        scores[j] = p["high" if j in association else "low"] - sum(cost[:2]) / 1000
            check(action in scores and scores[action] == max(scores.values()), "nonmaximal action")
            used.add(action)
        if mode == "replay":
            continue
        if not t and replacement is not None:
            action = replacement
        if action < 6:
            changed.symmetric_difference_update([wires[action]])
        elif action == 7:
            changed.clear()
        elif action == 6:
            x = initial[0] ^ sum(1 << j for j in moved_sockets())
            labeled[x] = read(x, pairs[goal][1 - side] if mode == "reader" else driver)

    if isinstance(row, dict) and "novel" in row:
        check(row["novel"] == len(labeled.keys() - set(initial)), "novel observations")
        check(row["true_fit"] == all(read(x, driver) == y for x, y in labeled.items()), "fit channel")
    # Recover every consistent signed bit from scratch. All scored holdouts
    # must agree on success, so every non-empty matched intersection has it.
    compatible = [(j, c) for j in range(6) for c in range(2)
                  if all((x >> j & 1) ^ c == y for x, y in labeled.items())]
    check(bool(compatible), "no exact fit")
    j, c = compatible[0]
    table = [(x >> j & 1) ^ c ^ target for x in range(64)]
    fresh = [x for x in range(64) if x not in labeled and read(x, a) != read(x, b)]
    check(len(fresh) >= 29 and all((table[x] == read(x, driver) ^ target) == success for x in fresh), "score")
    if common is not None:
        common.intersection_update(fresh)
        check(bool(common), "no common holdout")
    if mode == "restart":
        digest = hashlib.sha256(json.dumps(table, separators=(",", ":")).encode()).hexdigest()
        check(row["digest"] == digest, "restart table digest")
    return int(success * 1000) - fee


def contrast(r, trees):
    base = r["base"]
    result = Counter()

    def side(offset):
        return int(np.random.default_rng([base, offset, 715]).integers(2))

    for name in ("cut", "planner_cut"):
        block = r[name]
        original = board(base + 200, False)
        pair = original[0][original[1]]
        free = sorted(set(range(6)) - set(pair))
        first = block["proposed"]
        alt = (first + 1) % 6
        check(block["matched"] and first < 6 and alt == block["substitute"], "cut membership")
        for kind in ("target", "sham"):
            cell = block[kind]
            anchors = [min(pair), free[1], free[0]]
            if kind == "sham":
                anchors.reverse()
            sockets = {(first + j) % 6: v for j, v in enumerate(anchors)}
            rest = iter(sorted(set(range(6)) - set(anchors)))
            wiring = [sockets[j] if j in sockets else next(rest) for j in range(6)]
            world = (*original[:4], wiring, original[5])
            check(cell["before"] == cell["restored"] and cell["fee"] == 5, "cut restoration")
            check(all(int(cell[x][2][0]) == first for x in ("before", "after", "restored")), "first")
            check((wiring[first] in pair) == (kind == "target") and wiring[alt] not in pair, "causal link")
            check(kind != "target" or cell["before"][2][1] == "6", "missing measurement")
            fresh = set(range(64))
            before, after, _ = [play(world, side(200), cell[stage],
                                     replacement=alt if stage == "after" else None,
                                     trees=trees if name == "cut" else None, common=fresh)
                                for stage in ("before", "after", "restored")]
            check(abs(cell["loss"] * 1000 - (before - after)) < 1e-9, "reported loss")
            result[name] += (1 if kind == "target" else -1) * (before - after)
        check(abs(result[name] - block["excess"] * 1000) < 1e-9, "cut excess")

    pairs, g, *_ = board(base + 300, False)
    opts = [sorted(pairs[i % 3]) for i in (g, g + 1)]
    check(opts == r["goal"]["options"] and len(r["goal"]["first"]) == 2, "goals")
    both = all(j in opt for j, opt in zip(r["goal"]["first"], opts))
    check(both == r["goal"]["both"], "goal match")
    result["goals"] = 1000 * int(both)

    for n, key in enumerate(("joint", "solved", "high", "free")):
        w = board(base + (4 + n) * 100, False)
        if key == "solved":
            w[3][-1] ^= 1 << w[0][w[1]][0]
        check(len(r[key]) == 2, "missing control side")
        utility = sum(play(w, s, rec, key, 3 if not n else 4, trees=trees) for s, rec in enumerate(r[key]))
        result[key] = (960, 1000, 500, 1000)[n] - utility / 2
    return result


def training(h):
    # Signed-bit refit gains. The lexicographically first driver already wins
    # if correct. A fork improves it exactly when the pair is split and that
    # initial driver was wrong. Recompute observed bucket means, not selection.
    press = [[], []]
    sample = [[], []]
    for seed, n in [(620000000 + 10000 * h["seed"], 512), (712000000 + 1000 * h["seed"], 256)]:
        rng = np.random.default_rng(seed)
        for i in range(n):
            pairs, g, _, _, wire, _ = board(seed + i, bool(i % 2))
            drivers = pairs[g]
            wrong = drivers[int(rng.integers(2))] != min(drivers)
            paths = [(j,) for j in range(6)] if n == 512 else [(), *combinations(range(6), 2)]
            for path in paths:
                split = sum(wire[j] in drivers for j in path) == 1
                if len(path) == 1:
                    press[path[0] in drivers].append(wrong and split)
                sample[split].append(wrong and split)
    for tree, groups in zip(h["trees"], (press, sample)):
        check([tree["low"], tree["high"]] == [sum(g) / len(g) for g in groups], "practice returns")
    check(h["practice"]["readings"] == sum(map(len, sample)) == 7168, "practice count")


def billing(h):
    totals = Counter()
    def charge(seq, variant=""):
        moves = len(seq)
        totals["steps"] += moves
        totals["readings"] += seq.count("6")
        if variant != "free":
            totals["fees"] += (5 * sum(j < "6" for j in seq) + 20 * seq.count("7")
                               + (520 if variant == "high" else 30) * seq.count("6"))
    for r in h["rows"]:
        for variant in ("copies", "duplicate"):
            for name in set(CORE) - {"restart"}:
                for _ in range(2):  # real port and a shadow port
                    charge(r[variant][name]["seq"])
            for name in ("live", *BLIND, *OTHERS):
                charge(r[variant][name]["seq"])
        for name in ("cut", "planner_cut"):
            for kind in ("target", "sham"):
                for part in ("before", "after", "restored"):
                    charge(r[name][kind][part][2])
        for name in ("joint", "solved", "high", "free"):
            for row in r[name]:
                charge(row[2], name)
        for opening in r["goal"]["first"]:
            charge(str(opening) + "6")  # direct split implies a read, second action unlogged
    check(all(h["evaluation"][k] == v for k, v in totals.items()), "evaluation accounting")
    return totals


def bounds(observed, draws):
    if np.ptp(draws) == 0:
        return [float(observed)]  # sample only, no claim of zero population uncertainty
    return [float(observed), *np.percentile(draws, [2.5, 97.5]).tolist()]


def panel(rows, origin):
    labels = CORE + OTHERS + BLIND
    scores = np.zeros((2, len(labels), len(SEEDS)))
    raw = [0, 0]
    controls = []
    bill = Counter()
    for h, history in enumerate(rows):
        check(history["origin"] == origin and history["seed"] == h + 101, "foreign history")
        check(len(history["rows"]) == 48, "history size")
        control = Counter()
        trees = history["trees"]
        check([(t["feature"], t["threshold"]) for t in trees] ==
              [("addressed_max", 1), ("min(moved_max,stable_max)", 1)], "unexpected split")
        for i, r in enumerate(history["rows"]):
            base = origin + 1000 * (h + 101) + i
            check(r["base"] == base, "missing, duplicated or swapped recipient")
            control.update(contrast(r, trees))
            for v, key in enumerate(("copies", "duplicate")):
                x = r[key]
                check(set(x) == set(labels), "arm coverage")
                check(x["live"] == x["restored"], "restoration")
                check(all(x[k]["seq"] == x["live"]["seq"] for k in ("reader", "restart", "priority")),
                      "crossed-reader, fixed priority or restart divergence")
                w = board(base + v * 100)
                if v:
                    n = 2 if origin == 850000000 else 1
                    w[3][-n:] = w[3][:n][::-1]
                s = int(np.random.default_rng([base, v * 100, 715]).integers(2))
                fresh = set(range(64))
                for k, name in enumerate(labels):
                    scores[v, k, h] += play(w, s, x[name], name, trees=trees if name in CORE else None, common=fresh)
                raw[v] += int(x["live"]["quality"])
        controls.append(control)
        bill.update(billing(history))
    stats = {"charges": bill}
    for key in controls[0]:
        values = np.array([x[key] for x in controls]) / 48000
        stats[key] = bounds(values.mean(), values[DRAW].mean(1))
    stats["criteria"] = {"positive_cut": stats["cut"][1] > 0, "goals": stats["goals"][0] >= .75,
                         "regret": max(stats[k][0] for k in ("joint", "free", "solved", "high")) <= .05}
    for i, key in enumerate(("copies", "duplicate")):
        x = scores[i] / 48000
        m = x.mean(1)
        boot = x[:, DRAW].mean(2)
        best = np.argmax(m[-len(BLIND):])
        contrast_blind = bounds(m[0] - max(m[-len(BLIND):]), boot[0] - boot[-len(BLIND):].max(0))
        stats[key] = dict(solved=raw[i], total=384, net=m[0], best=BLIND[best],
                          blind_delta=contrast_blind, oracle_minus_live=oracle() - m[0],
                          live_minus={n: bounds(m[0] - m[k], boot[0] - boot[k])
                                      for k, n in enumerate(labels) if n in ("priority", "adaptive", "restart")})
        stats["criteria"].update({key + "_raw": raw[i] / 384 >= .8,
                                  key + "_margin": contrast_blind[0] >= .05,
                                  key + "_lower": contrast_blind[1] > 0})
    return stats


def oracle():
    # Under a uniform hidden pair, only a fresh press can improve the state
    # before the first hit. At a hit, reading immediately dominates delaying.
    return max(np.mean([.97 - .005 * hit if hit <= n else .5 - .005 * n
                        for hit, _ in combinations(range(1, 7), 2)]) for n in range(4))


def main():
    digest = hashlib.sha256()
    panels = {}
    shared = []
    for name, origin in (("again", 840000000), ("other", 850000000)):
        histories = []
        for seed in SEEDS:
            raw = Path(f"{name}_{seed}.json").read_bytes()
            digest.update(raw)
            histories.append(json.loads(raw))
        fields = [(r["seed"], r["practice"], r["trees"], r["shuffled"]) for r in histories]
        check(not shared or shared == fields, "practice mismatch")
        if not shared:
            for rec in histories:
                training(rec)
        shared = fields
        panels[name] = panel(histories, origin)
    check(digest.hexdigest() == RAW, "raw files changed")
    print(json.dumps(dict(scope="C14 development trace reconstruction only", sha256=RAW,
                          scores_and_fees=2 * 384 * (2 * (len(CORE) + len(OTHERS) + len(BLIND)) + 12 + 8),
                          histories=8, oracle=oracle(), panels=panels), indent=2))


if __name__ == "__main__":
    main()

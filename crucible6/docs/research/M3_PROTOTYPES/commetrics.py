"""M3 prototype: the communication-metric layer of contract v3 DRAFT section 8, as numpy ports of EGG
(facebookresearch/EGG v0.1.0 `egg/core/language_analysis.py`, MIT) checked against EGG's own doctest numbers, then
applied to the Track D logs of asymmetry.py with evaluator-side meanings and permutation / random-message nulls.

    cd crucible6 && CUDA_VISIBLE_DEVICES="" taskset -c 104-111 PYTHONPATH=src \
        /workspace/venvs/crucible/bin/python docs/research/M3_PROTOTYPES/commetrics.py
(torch is used ONLY to regenerate EGG's seeded doctest sample for the posdis golden value.)
"""
from __future__ import annotations

import json
import os
from collections import Counter

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------------------------- metrics (draft 8.2)
def _key(x):
    return tuple(np.asarray(x).reshape(-1).tolist()) if np.ndim(x) else x


def entropy(items) -> float:
    """Plug-in entropy in bits of the empirical distribution of (hashable) items."""
    c = np.array(list(Counter(_key(x) for x in items).values()), float)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def mutual_info(xs, ys) -> float:
    return entropy(xs) + entropy(ys) - entropy([(_key(x), _key(y)) for x, y in zip(xs, ys)])


def levenshtein(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def message_distances(messages, message_dist="edit"):
    if message_dist != "edit":
        return pdist(np.asarray(messages), message_dist)
    msgs = [tuple(x) for x in messages]
    cache = {}
    out = np.empty(len(msgs) * (len(msgs) - 1) // 2)
    k = 0
    for i in range(len(msgs)):
        for j in range(i + 1, len(msgs)):
            key = (msgs[i], msgs[j])
            if key not in cache:
                cache[key] = levenshtein(msgs[i], msgs[j]) / ((len(msgs[i]) + len(msgs[j])) / 2)
            out[k] = cache[key]
            k += 1
    return out


def topsim(meanings, messages, meaning_dist="hamming", message_dist="edit", sd=None) -> float:
    """EGG TopographicSimilarity.compute_topsim: Spearman rho between pairwise meaning and message distances;
    'edit' = Levenshtein / mean length of the pair (precomputed message distances may be passed as sd)."""
    md = pdist(np.asarray(meanings), meaning_dist)
    sd = message_distances(messages, message_dist) if sd is None else sd
    return float(spearmanr(md, sd).correlation)


def gap_mi_first_second(attributes, representations) -> float:
    """EGG: mean over non-constant representation positions j of (MI_1 - MI_2) / H(r_j), MI_1 >= MI_2 the two
    largest MI(attribute_i; r_j)."""
    A = np.asarray(attributes)
    R = np.asarray(representations)
    gaps, n = [], 0
    for j in range(R.shape[1]):
        h = entropy(R[:, j])
        mis = sorted((mutual_info(A[:, i], R[:, j]) for i in range(A.shape[1])), reverse=True)
        if h > 0:
            gaps.append((mis[0] - mis[1]) / h)
            n += 1
    return float(sum(gaps) / n) if n else float("nan")


def posdis(attributes, messages) -> float:
    return gap_mi_first_second(attributes, messages)


def bosdis(attributes, messages, vocab_size) -> float:
    M = np.asarray(messages)
    hist = np.stack([(M == v).sum(-1) for v in range(vocab_size)], axis=1)[:, 1:]   # symbol 0 (silence/eos) ignored
    return gap_mi_first_second(attributes, hist)


# ---------------------------------------------------------------------------------------------- golden tests
def golden() -> dict:
    out = {}
    out["entropy_dict"] = entropy(["a", "b"]) == 1.0
    out["calc_entropy"] = bool(np.isclose(entropy([(1, 2), (3, 4)]), 1.0))
    words = ["cat", "dog", "pen", "ben", "ten"]
    mean = [[ord(c) for c in w] for w in words]
    out["topsim_hamming"] = round(topsim(mean, mean, "hamming", "hamming"), 6) == 1.0
    out["topsim_edit"] = round(topsim(mean, [list(m) for m in mean], "hamming", "edit"), 6) == 1.0
    try:
        import torch
        torch.manual_seed(0)
        a1 = torch.randint(low=0, high=10, size=(1000, 1))
        a2 = torch.randint(low=0, high=10, size=(1000, 1))
        attrs = torch.cat([a1, a2], dim=1).numpy()
        out["posdis_value"] = round(posdis(attrs, attrs), 6)
        out["posdis_egg_0.978656"] = out["posdis_value"] == 0.978656
        out["posdis_padded_0.978656"] = round(posdis(attrs, np.concatenate([attrs, np.zeros_like(attrs)], 1)),
                                              6) == 0.978656
    except ImportError:
        out["posdis_egg_0.978656"] = "torch unavailable"
    attrs = [[i, j] for i in range(4) for j in range(4)]
    msgs = [[0, 0, 4], [0, 0, 5], [0, 0, 6], [0, 0, 7], [1, 4, 1], [1, 5, 1], [1, 6, 1], [1, 7, 1],
            [2, 4, 2], [2, 5, 2], [2, 6, 2], [2, 7, 2], [3, 4, 3], [3, 3, 5], [3, 3, 6], [3, 3, 7]]
    out["bosdis_value"] = bosdis(attrs, msgs, vocab_size=3)        # float64; EGG computes in float32
    out["bosdis_chaabouni_1.0"] = round(out["bosdis_value"], 6) == 1.0
    return out


# ---------------------------------------------------------------------------------------------- applied to logs
def report(meanings, messages, vocab, rng, n_perm=200, n_max=600, attrs_multi=True):
    Z = np.asarray(meanings)
    M = np.asarray(messages)
    if len(Z) > n_max:                                    # topsim is O(n^2): seeded subsample
        idx = rng.choice(len(Z), n_max, replace=False)
        Zs, Ms = Z[idx], M[idx]
    else:
        Zs, Ms = Z, M
    r = {"n_emissions": int(len(Z)), "H_message_bits": entropy(M), "H_meaning_bits": entropy(Z),
         "MI_bits": mutual_info(M, Z)}
    r["MI_normalised"] = r["MI_bits"] / r["H_meaning_bits"] if r["H_meaning_bits"] > 0 else None
    null_mi = [mutual_info(M, Z[rng.permutation(len(Z))]) for _ in range(n_perm)]
    r["MI_null_mean"], r["MI_null_p99"] = float(np.mean(null_mi)), float(np.percentile(null_mi, 99))
    r["MI_p_perm"] = (1 + sum(x >= r["MI_bits"] for x in null_mi)) / (1 + n_perm)
    if len(set(map(_key, Zs))) > 1 and len(set(map(_key, Ms))) > 1:
        sd = message_distances([tuple(m) for m in Ms])
        r["topsim"] = topsim(Zs, Ms, sd=sd)
        null_ts = [topsim(Zs[rng.permutation(len(Zs))], Ms, sd=sd) for _ in range(100)]
        r["topsim_null_mean"], r["topsim_null_max"] = float(np.mean(null_ts)), float(np.max(null_ts))
    if attrs_multi and Z.ndim == 2 and Z.shape[1] >= 2:
        r["posdis"] = posdis(Z, M)
        r["bosdis"] = bosdis(Z, M, vocab)
        Zp = Z[rng.permutation(len(Z))]
        r["posdis_permuted"] = posdis(Zp, M)
        r["bosdis_permuted"] = bosdis(Zp, M, vocab)
    return r


def main():
    out = {"golden_vs_egg_doctests": golden()}
    with open(os.path.join(HERE, "asymmetry_comm_logs.json")) as f:
        logs = json.load(f)
    rng = np.random.default_rng(0)
    res = {}
    for name, vocab in (("scout_forager", 4), ("expert_novice", 7)):
        ep = logs[name]["intact"]
        Z = [tuple(z) for e in ep for z in e["meanings"]]
        M = [tuple(m) for e in ep for m in e["messages"]]
        r = {"scripted_protocol": report(Z, M, vocab, rng)}
        # random-message control (draft 8.3 C3): i.i.d. draws from the channel marginal of the same emissions
        Mr = [M[i] for i in rng.integers(0, len(M), len(M))]
        r["random_messages"] = report(Z, Mr, vocab, rng)
        if name == "scout_forager":
            # the same information, recoded holistically (one symbol per (v, h) pair): referential but not
            # compositional -> MI unchanged, posdis/topsim lower (the metrics separate the two)
            Mh = [((m[0] - 1) * 3 + (m[1] - 1) + 1, 0) for m in M]
            r["holistic_recode"] = report(Z, Mh, 10, rng)
        res[name] = r
    out["metrics"] = res
    with open(os.path.join(HERE, "commetrics_results.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()

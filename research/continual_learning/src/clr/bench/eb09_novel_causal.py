"""E-B9 — novel causal compositions with sealed evaluation worlds (DIRECTIVE Part 5 §25 E-B9, §15).

Hidden structure (built on clr.worlds, IMPL-W's causal worlds, reused unchanged)
------------------------------------------------------------------------------
A factored world family (``clr.worlds.WorldFamily``): n observed state variables, m actions, fixed parent slots per
variable, and a library of M mechanisms of four types (linear, saturating, gated, threshold). A *variant* assigns
one library mechanism to each variable; the transition target is y = s' - s (one step), input [s, a, context].
Training uses ``n_train_variants`` variants (with recurrence) collected under ``regime`` ("iid", "interventional",
"observational" — the last confounds actions with states through a fixed behaviour policy).

Novel compositions: variants never trained whose every (variable, mechanism) pair occurred in training
(``novel_*``) — split into a DEV pool and an independently drawn SEALED pool of evaluation worlds (disjoint
variants, test states from separate random streams). ``novelslot_*``: novel compositions in which one variable
additionally carries a mechanism that was trained only on OTHER variables (transfer of a mechanism across variables;
strictly harder; ``private["untrained_pair_variables"]`` lets the evaluator score that variable separately).
Context (``context``): "codes" — each variable shows its mechanism's code vector (the
observable property used by IMPL-W, a privileged cue: it identifies the mechanism exactly); "noisy_codes" (default)
— codes + Gaussian noise ``code_noise`` per sample; "none" — no context (novel worlds are then only learnable from
the few-shot ``adaptation`` events).

Every novel capability carries public few-shot adaptation events (``Episode.adaptation[cid]``: ``k_shot`` events
from that world), used by the evaluator on a COPY of the learner to measure whether cumulative learning makes novel
combinations easier (sample efficiency vs a fresh learner on the same adaptation events, §11 G). Splits: dev_anchor
/ sealed (in-region i.i.d. states, independent actions) and unseen_region (the held-out state shell of
clr.worlds). Oracle = noise-free one-step delta.

Difficulty knobs: n_state, n_action, n_mech, n_hidden, delay, regime, context, code_noise, n_train_variants,
n_tasks, n_train, n_novel (per pool), n_novelslot, k_shot, noise (world transition noise).
"""
from __future__ import annotations

import dataclasses

import numpy as np

from .. import worlds as W
from .contract import Capability, Episode, Rngs, batch_events, regular_eval_points, resolve, seed_role

FAMILY, VERSION = "E-B9", "1"

DEFAULTS = dict(n_state=6, n_action=2, n_mech=8, n_hidden=0, delay=0, regime="iid", context="noisy_codes",
                code_noise=0.3, n_train_variants=12, n_tasks=36, n_train=200, n_novel=6, n_novelslot=4, k_shot=2,
                noise=0.02, n_eval=160, batch=20, n_eval_points=16)

KNOBS = {
    "n_state": "observed variables", "n_action": "actions", "n_mech": "library size M",
    "n_hidden": "hidden AR(1) confounders (targets then depend on unobserved state; oracle privileged)",
    "delay": "action delay (the action queue is unobserved here; use E-B10 level 5 for delayed outcomes)",
    "regime": "'iid' | 'interventional' | "
    "'observational' training data", "context": "'codes' | 'noisy_codes' | 'none'",
    "code_noise": "noise std on codes (unit-norm)", "n_train_variants": "trained variants",
    "n_tasks": "training tasks (variants recur)", "n_train": "samples per task",
    "n_novel": "novel-composition worlds per pool (dev and sealed)", "n_novelslot": "novel-slot worlds",
    "k_shot": "adaptation events per novel world", "noise": "transition noise of the world",
}

PRESETS = {"calib": {}, "codes": dict(context="codes"), "no_context": dict(context="none"),
           "observational": dict(regime="observational")}


def make(config: dict | None = None, seed: int = 0) -> Episode:
    cfg = resolve(DEFAULTS, config)
    R = Rngs(FAMILY, seed)
    rs, rtr = R("structure"), R("train")
    spec = W.WorldSpec(n_state=cfg["n_state"], n_action=cfg["n_action"], n_hidden=cfg["n_hidden"],
                       n_mech=cfg["n_mech"], delay=cfg["delay"], noise=cfg["noise"], seed=R.int_seed("world"))
    fam = W.WorldFamily(spec)
    n, m = fam.n, fam.m
    variants = []
    seen = set()
    while len(variants) < cfg["n_train_variants"]:
        v = tuple(int(q) for q in fam.random_variant(rs))
        if v not in seen:
            seen.add(v)
            variants.append(v)
    pairs = {(j, v[j]) for v in variants for j in range(n)}
    mech_trained = {k for (_, k) in pairs}
    pools = {"dev": [], "sealed": [], "slot": []}
    for pool_name, rng_name, want in (("dev", "novel_dev", cfg["n_novel"]), ("sealed", "novel_sealed", cfg["n_novel"]),
                                      ("slot", "novel_slot", cfg["n_novelslot"])):
        rp = R(rng_name)
        tries = 0
        while len(pools[pool_name]) < want and tries < 200000:
            tries += 1
            # a novel composition of trained (variable, mechanism) pairs ...
            v = [int(rp.choice([k for (jj, k) in pairs if jj == j])) for j in range(n)]
            if pool_name == "slot":
                # ... in which one variable gets a mechanism trained only on OTHER variables
                j = int(rp.integers(n))
                cand = sorted(k for k in mech_trained if (j, k) not in pairs)
                if not cand:
                    continue
                v[j] = int(rp.choice(cand))
            v = tuple(v)
            if v in seen:
                continue
            seen.add(v)
            pools[pool_name].append(v)
    ctx_dim = 0 if cfg["context"] == "none" else fam.context_dim("codes")

    def ctx_rows(rng, v, N):
        if cfg["context"] == "none":
            return np.zeros((N, 0))
        c = np.repeat(fam.context(np.array(v), "codes"), N, 0)
        if cfg["context"] == "noisy_codes":
            c = c + cfg["code_noise"] * rng.standard_normal(c.shape)
        return c

    def iid_split(rng, v, N, region):
        S = fam.sample_init(N, rng, region)
        A = rng.uniform(-1, 1, (N, m))
        Sn = fam.step(np.array(v), S, A, rng, noise=True)
        Sc = fam.step(np.array(v), S, A, rng, noise=False)
        x = np.concatenate([S[:, :n], A, ctx_rows(rng, v, N)], 1)
        return (x, Sn[:, :n] - S[:, :n]), Sc[:, :n] - S[:, :n]

    order = list(rtr.permutation(len(variants))) + \
        list(rtr.integers(0, len(variants), max(0, cfg["n_tasks"] - len(variants))))
    events, boundaries, first_end, seq = [], [], {}, []
    for t in range(cfg["n_tasks"]):
        i = int(order[t])
        v = variants[i]
        seq.append(i)
        xs, A, Y = W.collect(fam, np.array(v), cfg["n_train"], rtr, regime=cfg["regime"], region="in")
        x = np.concatenate([xs, A, ctx_rows(rtr, v, len(xs))], 1)
        if t > 0:
            boundaries.append(len(events))
        events += batch_events(x, Y, cfg["batch"])
        first_end.setdefault(i, len(events) - 1)
    caps, adaptation = [], {}
    rdev, rsea, run = R("dev_anchor"), R("sealed"), R("unseen_region")
    ne = cfg["n_eval"]
    for i, v in enumerate(variants):
        if i not in first_end:
            continue
        splits, orc = {}, {}
        for name, rng, reg in (("dev_anchor", rdev, "in"), ("sealed", rsea, "in"), ("unseen_region", run, "ood")):
            splits[name], orc[name] = iid_split(rng, v, ne, reg)
        caps.append(Capability(f"variant_{i}", first_end[i], "regression", splits,
                               private={"oracle": orc, "mech_ids": list(v)}))
    radapt = R("adaptation")
    for pool_name, lst in pools.items():
        for j, v in enumerate(lst):
            cid = {"dev": "novel_dev", "sealed": "novel_sealed", "slot": "novelslot"}[pool_name] + f"_{j}"
            splits, orc = {}, {}
            if pool_name == "sealed":      # sealed evaluation worlds: both splits from independent sealed streams
                rngs = (("dev_anchor", R(f"sealed_world_a_{j}")), ("sealed", R(f"sealed_world_b_{j}")))
            else:
                rngs = (("dev_anchor", rdev), ("sealed", rsea))
            for name, rng in rngs:
                splits[name], orc[name] = iid_split(rng, v, ne, "in")
            xs, A, Y = W.collect(fam, np.array(v), cfg["k_shot"] * cfg["batch"], radapt, regime=cfg["regime"],
                                 region="in")
            adaptation[cid] = batch_events(np.concatenate([xs, A, ctx_rows(radapt, v, len(xs))], 1), Y, cfg["batch"])
            new_pairs = [j for j in range(n) if (j, v[j]) not in pairs]
            caps.append(Capability(cid, None, "regression", splits,
                                   private={"oracle": orc, "mech_ids": list(v), "pool": pool_name, "novel": True,
                                            "untrained_pair_variables": new_pairs}))
    in_dim = n + m + ctx_dim
    return Episode(FAMILY, VERSION, cfg, int(seed), seed_role(seed), "regression", in_dim, n, 0, events, boundaries,
                   caps, regular_eval_points(len(events), cfg["n_eval_points"]),
                   protocol={"metrics": ["G", "C", "D"],
                             "zero_shot": "score novel_* before any adaptation",
                             "few_shot": "copy the learner, feed adaptation[cid] in order, score after each event; "
                                         "same for a fresh learner (sample-efficiency ratio)",
                             "final_claims": "use the novel_sealed pool of SEALED-seed episodes only"},
                   public_info={"in_dim": in_dim, "out_dim": n, "x_layout": f"[s({n}), a({m}), ctx({ctx_dim})]"},
                   private={"train_variants": variants, "task_sequence": seq, "pools": pools,
                            "pairs_trained": sorted(pairs), "spec": dataclasses.asdict(spec),
                            "ground_truth": fam.ground_truth()},
                   adaptation=adaptation)

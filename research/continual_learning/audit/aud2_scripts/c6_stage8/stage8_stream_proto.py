"""Stage-8 stream prototype (scratch; the real adapter would live in clr/stage8/ and run the simulator part in a
child process): a stream of predictive tasks built from seeded M4 worlds.

Task = one world (mechanism set). Example = (learner observation of slot 0 at tick t, flattened; one-hot action a_t)
-> realised observation bins (learner's own coarse bins, C6 evalx.l2.spec.obs_bins_np) of the 3 front cells x
(matter + heat) channels at t+1. Labels are computed by the simulator (reference step with the TRUE params): exact.
Stream structure (simulator-side meta only):
  * NEW tasks: fresh dev seeds of the NOVEL-SKELETON train configuration (skeleton part A, public salt);
  * EXACT RECURRENCES: an earlier task's seed under a changed layout knob (same chemistry + same rx_cond, new terrain);
  * HELD-OUT tasks: skeleton part B (never trained); worlds with split violations are skipped.
usage: stage8_stream_proto.py N_TASKS [N_EX]
"""
from __future__ import annotations

import dataclasses
import json
import sys
import time

import numpy as np

from crucible6 import gen, law, ref, schema
from crucible6.evalx.l2.spec import obs_bins_np, registered_cells
from crucible6.gen import mechsplit
from crucible6.gen.families4 import dev_seeds, family_config
from stage8_proto import learner_obs, mechanism_record

SALT = "public:clr-stage8-s1"          # public salt: fine for development; a sealed run uses an evaluator-held salt
LAYOUT_B = dict(rock_fraction=0.2, n_sources=3, deposit_fraction=0.15)


def examples(cfg, params, s0, n: int, rng):
    """(x float32 [n, D], y int32 [n, 3*(K+1)]) from a behaviour policy biased to heat/grasp/react near matter."""
    K, A = cfg.chemistry.n_species, cfg.n_agents
    n_act = schema.n_actions(cfg)
    heat, react = schema.a_heat(cfg), schema.a_react(cfg)
    cells = registered_cells(cfg)
    ci, cj = np.array([c[0] for c in cells]), np.array([c[1] for c in cells])
    chans = [3 + k for k in range(K)] + [3 + K]            # matter_0..K-1, heat (env.observe grid layout)
    xs, ys = [], []
    s = s0
    o = learner_obs(cfg, params, s)
    u0 = np.zeros((A, schema.utter_bandwidth(cfg)), np.int32)
    while len(xs) < n:
        if not s["agent_alive"][0]:
            s = s0
            o = learner_obs(cfg, params, s)
        a = np.zeros(A, np.int32)
        r = rng.random()
        a[0] = heat if r < 0.35 else react if r < 0.45 else int(rng.integers(0, n_act))
        s1, _ = ref.step(cfg, params, s, a, u0)
        o1 = learner_obs(cfg, params, s1)
        x = np.concatenate([o["grid"][0].ravel(), o["vec"][0], np.eye(n_act, dtype=np.float32)[a[0]]])
        y = obs_bins_np(o1["grid"][0][ci, cj][:, chans], 4).ravel()
        xs.append(x); ys.append(y)
        s, o = s1, o1
    return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.int32)


def build(n_tasks: int, n_ex: int, recur_every: int = 4, heldout_every: int = 5):
    base = family_config("M4-thermal")
    tr_cfg, te_cfg = mechsplit.split_pair(base, "NOVEL-SKELETON", (SALT,))
    layout_cfg = dataclasses.replace(tr_cfg, **LAYOUT_B)
    new_seeds = iter(dev_seeds("M4-thermal", 10 * n_tasks, tag="clr-stage8/stream-train"))
    ho_seeds = iter(dev_seeds("M4-thermal", 10 * n_tasks, tag="clr-stage8/stream-heldout"))
    tasks, seen_new = [], []
    rng = np.random.default_rng(0)
    for t in range(n_tasks):
        if t % heldout_every == heldout_every - 1:
            kind, cfg = "heldout", te_cfg
            while True:
                seed = next(ho_seeds)
                p = gen.generate(cfg, seed)
                if not mechsplit.violations(cfg, p):
                    break
        elif seen_new and t % recur_every == recur_every - 1:
            kind, cfg, seed = "recur_exact", layout_cfg, seen_new[int(rng.integers(len(seen_new)))]
            p = gen.generate(cfg, seed)
        else:
            kind, cfg = "new", tr_cfg
            while True:
                seed = next(new_seeds)
                p = gen.generate(cfg, seed)
                if not mechsplit.violations(cfg, p):
                    break
            seen_new.append(seed)
        s0 = gen.initial_state(cfg, p, seed)
        x, y = examples(cfg, p, s0, n_ex, np.random.default_rng(seed))
        k = n_ex * 3 // 4
        mech = mechanism_record(cfg, p)            # SIMULATOR/EVALUATOR-SIDE meta, never a learner input
        tasks.append({"task_id": t, "kind": kind, "x_train": x[:k], "y_train": y[:k], "x_test": x[k:], "y_test": y[k:],
                      "meta": {"seed": seed, "cfg": cfg.to_json(), "skeletons": mech["cond"]["skeleton"],
                               "shapes": mech["cond"]["shape"], "network": mech["network"],
                               "chem_topology": mech["topology"]}})
    return tasks


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    n_ex = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    t0 = time.perf_counter()
    tasks = build(n, n_ex)
    dt = time.perf_counter() - t0
    tr_sk = {s for t in tasks if t["kind"] != "heldout" for s in t["meta"]["skeletons"]}
    ho_sk = {s for t in tasks if t["kind"] == "heldout" for s in t["meta"]["skeletons"]}
    shapes = [set(t["meta"]["shapes"]) for t in tasks if t["kind"] == "new"]
    shared = sum(bool(shapes[i] & set().union(*shapes[:i])) for i in range(1, len(shapes)))
    rec = [t for t in tasks if t["kind"] == "recur_exact"]
    same_net = sum(any(u["meta"]["network"] == t["meta"]["network"] for u in tasks if u["kind"] == "new") for t in rec)
    # a trivial learner-side baseline: predict the current-bin persistence for the front cells (from x)
    print(json.dumps({"tasks": n, "examples_per_task": n_ex, "build_s": round(dt, 1), "s_per_task": round(dt / n, 2),
                      "x_dim": int(tasks[0]["x_train"].shape[1]), "y_dim": int(tasks[0]["y_train"].shape[1]),
                      "kinds": {k: sum(t["kind"] == k for t in tasks) for k in ("new", "recur_exact", "heldout")},
                      "train_skeletons": len(tr_sk), "heldout_skeletons": len(ho_sk),
                      "heldout_skeleton_overlap_with_train": len(tr_sk & ho_sk),
                      "new_tasks_sharing_a_shape_with_an_earlier_task": f"{shared}/{len(shapes) - 1}",
                      "exact_recurrences_with_identical_network_fp": f"{same_net}/{len(rec)}",
                      "label_bin_histogram": np.bincount(np.concatenate([t['y_train'].ravel() for t in tasks]), minlength=4).tolist()}))

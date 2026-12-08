#!/usr/bin/env python3
"""CAM-REHAB-B5: fresh-process persistence of experience-derived improvements (DIRECTIVE Part 6 item 8).

Process 1 (train): governed CAM schedule + versioned analytic head (frozen snapshot v0) on 4 families; evaluates the
held-out panel; saves the full governed state (clr.verify.save_state, checksummed); then SIGKILLs itself.
Process 2 (fresh interpreter, different random initialisation, EMPTY experience store = retrieval impossible, no
carried context, no slot state): loads the state through the audited ``restore`` pathway and re-evaluates. Reported:
bitwise equality of every prediction with process 1; held-out effect of each persistent component by ablation
(initial parameters; world head reset to its initial values; experiential group reset; analytic statistics reset to
the prior; CAM warm-start semantics, i.e. fast Bayesian state reset).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import signal
import subprocess
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from rehab_b.analytic_head import FeatureSnapshot, VersionedAnalyticHead  # noqa: E402
from rehab_b.camsim import CamConfig, CamLearner, RehabWorld, WorldConfig, eval_panel, panel_batch, to_batch  # noqa: E402
from rehab_b.persistence import full_digest, load_full, save_full  # noqa: E402
from rehab_b.runutil import RESULTS, run_cell, write_json  # noqa: E402
from rehab_b.sim import Sim  # noqa: E402

EXP = "CAM-REHAB-B5"
FAMS = (0, 1, 2, 3)


def setup(seed_init: int, seed_world: int):
    wc, cc = WorldConfig(), CamConfig()
    L = CamLearner(wc, cc, seed=seed_init)
    W = RehabWorld(wc, seed_world)
    S = Sim(L, W, seed_world, mode="governed")
    head = VersionedAnalyticHead(FeatureSnapshot(L.model, "v0"), L.model.base.fast_prior.prior("real"))
    S.op.registry.add_aux("analytic", head.state_dict, head.load_state_dict)
    S.op.adopt("structural registration of the versioned analytic head")
    return wc, cc, L, W, S, head


@torch.no_grad()
def predictions(L, head, panel):
    m = L.model
    was = m.training
    m.eval()
    pb = panel_batch(panel)
    enc = m.encode(pb)
    out = {"world_p": torch.sigmoid(m.world_logits(enc["z"])).numpy(),
           "value_q": torch.sigmoid(m.value_logits(enc["z"])).numpy(),
           "policy_logits": m.policy_logits(enc["z"]).numpy(),
           "fast_mean": L.fast.predict(enc["phi"].double(), "real")[0].numpy(),
           "analytic_mean": head.predict(pb)[0]}
    m.train(was)
    return out


def scores(pred, panel):
    pt = panel["p_true"].clip(1e-9, 1 - 1e-9)
    p = pred["world_p"].astype(np.float64).clip(1e-6, 1 - 1e-6)
    kl = float((pt * np.log(pt / p) + (1 - pt) * np.log((1 - pt) / (1 - p))).mean())
    tr = panel["real_true"]
    return {"world_kl": kl, "world_regret": float((pt.max(1) - pt[np.arange(len(pt)), p.argmax(1)]).mean()),
            "fast_mse": float(((pred["fast_mean"] - tr) ** 2).mean()),
            "analytic_mse": float(((pred["analytic_mean"] - tr) ** 2).mean())}


def train_blocks(S, L, head, fams, block, seen) -> None:
    for fam in fams:
        for _ in range(block):
            S.decision(fam)
            new = [j for j in range(len(L.store)) if L.store[j].get("matured") and j not in seen]
            if new:
                seen.update(new)
                b = to_batch([L.store[j] for j in new])
                S.op.apply("analytic", head.update_batch, b, b["chosen"], b["y_real"].numpy())
        S.end_family(fam)


CONT_FAMS = (0,)          # continuation after the restart: family 0 revisited


def sim_state(S, L, seen) -> dict:
    """Environment / episodic side (not learned parameters): the experience store, pending outcomes, the world's
    sampling RNG. Needed only to continue the SAME event stream after a restart (twin comparison)."""
    return {"store": L.store, "pending": S.pending, "queue": S.queue, "episode": S.episode, "ep_id": S.ep_id,
            "n_decisions": S.n_decisions, "world_rng": S.rng.bit_generator.state, "seen": sorted(seen)}


def set_sim_state(S, L, st) -> set:
    L.store = st["store"]
    S.pending, S.queue, S.episode = st["pending"], st["queue"], st["episode"]
    S.ep_id, S.n_decisions = st["ep_id"], st["n_decisions"]
    S.rng.bit_generator.state = st["world_rng"]
    return set(st["seen"])


def train_phase(seed: int, block: int, out: str) -> None:
    torch.set_num_threads(1)
    wc, cc, L, W, S, head = setup(seed, seed)
    panel = W.panel(seed, 24, FAMS)
    pre = scores(predictions(L, head, panel), panel)
    seen = set()
    train_blocks(S, L, head, FAMS, block, seen)
    with open(os.path.join(out, "sim_state.pkl"), "wb") as f:
        pickle.dump(sim_state(S, L, seen), f)
    pred = predictions(L, head, panel)
    np.savez(os.path.join(out, "pred_process1.npz"), **pred)
    save_full(S.op, os.path.join(out, "state.npz"), extra={"seed": seed, "block": block})
    write_json(os.path.join(out, "train.json"), {"before_training": pre, "after_training": scores(pred, panel),
                                                 "full_digest": full_digest(S.op), "n_records": len(L.store),
                                                 "op_stats": dict(S.op.stats), "pid": os.getpid()})
    sys.stdout.flush()
    os.kill(os.getpid(), signal.SIGKILL)                       # no clean shutdown: the state on disk is all there is


def eval_phase(seed: int, out: str) -> None:
    torch.set_num_threads(1)
    wc, cc, L, W, S, head = setup(seed + 12345, seed)          # different initial values in the fresh process
    panel = W.panel(seed, 24, FAMS)
    assert len(L.store) == 0                                    # retrieval disabled: no episodic record exists here
    fresh_scores = scores(predictions(L, head, panel), panel)
    sd = load_full(S.op, os.path.join(out, "state.npz"))
    pred = predictions(L, head, panel)
    p1 = dict(np.load(os.path.join(out, "pred_process1.npz")))
    bitwise = {k: bool(np.array_equal(pred[k], p1[k])) for k in p1}
    train = json.load(open(os.path.join(out, "train.json")))
    restored = scores(pred, panel)
    # ablations (evaluation-only copies; the governed state is not modified)
    init = CamLearner(wc, cc, seed=seed)                        # the training run's initial values
    init_head = VersionedAnalyticHead(FeatureSnapshot(init.model, "v0"), init.model.base.fast_prior.prior("real"))
    abl = {"initial_parameters": scores(predictions(init, init_head, panel), panel)}
    def clone(L):                                               # evaluation-only copy (model + fast state)
        return types.SimpleNamespace(model=copy.deepcopy(L.model), fast=L.fast.clone())

    Lc = clone(L)
    Lc.model.world.load_state_dict(init.model.world.state_dict())
    abl["world_head_reset"] = scores(predictions(Lc, head, panel), panel)
    Lc = clone(L)
    with torch.no_grad():
        for p, q in zip(Lc.model.experiential_params(), init.model.experiential_params()):
            p.copy_(q)
    abl["experiential_reset"] = scores(predictions(Lc, head, panel), panel)
    hc = copy.deepcopy(head)
    hc.blocks[hc.current] = hc._empty()
    hc._materialise()
    abl["analytic_stats_reset"] = scores(predictions(L, hc, panel), panel)
    Lc = clone(L)
    Lc.fast.reset(prior=Lc.model.base.fast_prior)               # CAM warm start (agent.py:4668 per audit)
    abl["cam_warm_start_fast_reset"] = scores(predictions(Lc, head, panel), panel)
    # negative control (E-B11 (b)): one array perturbed by one ulp inside the file, checksums left as they were
    neg = {}
    try:
        import shutil
        bad = os.path.join(out, "state_ulp.npz")
        z = dict(np.load(os.path.join(out, "state.npz")))
        key = next(k for k in sorted(z) if k != "__meta__" and z[k].dtype == np.uint8 and z[k].size >= 4096)
        a = z[key].copy()
        f32 = a.view(np.float32)
        f32[0] = np.nextafter(f32[0], np.float32(np.inf))
        z[key] = f32.view(np.uint8)
        np.savez(bad, **z)
        shutil.copy(os.path.join(out, "state.npz.sha256"), bad + ".sha256")
        try:
            load_full(S.op, bad)
            neg["ulp_corruption_detected"] = False
        except Exception as e:  # noqa: BLE001
            neg["ulp_corruption_detected"] = True
            neg["error"] = f"{type(e).__name__}: {str(e)[:160]}"
        os.remove(bad)
        os.remove(bad + ".sha256")
    except Exception as e:  # noqa: BLE001
        neg["control_error"] = f"{type(e).__name__}: {e}"
    res = {"seed": seed, "bitwise_equal_predictions": bitwise, "all_bitwise": all(bitwise.values()),
           "negative_control_ulp": neg,
           "full_digest_equal": full_digest(S.op) == train["full_digest"],
           "process1": train["after_training"], "before_training": train["before_training"],
           "fresh_init_before_load": fresh_scores, "restored": restored, "ablations": abl,
           "store_records_in_eval_process": len(L.store), "saved_log_head": sd["meta"]["log_head"],
           "restore_logged": S.op.log[-1]["pathway"] == "restore" and S.op.log[-1]["status"] == "committed"}
    write_json(os.path.join(out, "eval.json"), res)


def cont_phase(seed: int, block: int, out: str, mode: str) -> None:
    """mode 'twin': never restarted (trains FAMS then CONT_FAMS in one process); 'restart': fresh process, full
    governed restore + sim state, then CONT_FAMS; 'cam': fresh process, CAM-checkpoint semantics (weights, persistent
    buffers, the two learner optimisers + schedules, anchors; NOT the consequence-refresh optimiser, the fast state
    (reset to the learned prior), the learner RNGs), then CONT_FAMS. Records the full-state digest and scores."""
    torch.set_num_threads(1)
    if mode == "twin":
        wc, cc, L, W, S, head = setup(seed, seed)
        seen = set()
        train_blocks(S, L, head, FAMS, block, seen)
    else:
        wc, cc, L, W, S, head = setup(seed + 12345, seed)
        fresh = S.op.registry.snapshot()
        load_full(S.op, os.path.join(out, "state.npz"))
        if mode == "cam":
            def cam_semantics():
                S.op.registry.set_opt_state("refresh", fresh["opt"]["refresh"])
                L.fast.reset(prior=L.model.base.fast_prior)
                for name in ("learner_rng", "anchor_gen", "torch"):
                    from rehab_b.operator import _rng_set
                    _rng_set(S.op.registry.rngs[name][0], fresh["rng"][name])
                persistent = set(L.model.state_dict().keys())
                with torch.no_grad():
                    for k, b in S.op.registry.named_buffers().items():
                        if k.startswith("buffer:model.") and k[len("buffer:model."):] not in persistent:
                            b.copy_(fresh["buffers"][k])
            S.op.apply("restore", cam_semantics, context={"semantics": "CAM checkpoint"})
        with open(os.path.join(out, "sim_state.pkl"), "rb") as f:
            seen = set_sim_state(S, L, pickle.load(f))
    d_before = S.op.registry.digests()
    panel = W.panel(seed, 24, FAMS)
    train_blocks(S, L, head, CONT_FAMS, block, seen)
    write_json(os.path.join(out, f"cont_{mode}.json"),
               {"mode": mode, "digests": S.op.registry.digests(), "digests_at_restart": d_before,
                "scores": scores(predictions(L, head, panel), panel), "full_digest": full_digest(S.op)})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="driver", choices=["driver", "train", "eval", "twin", "restart", "cam"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--block", type=int, default=48)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.phase == "train":
        return train_phase(args.seed, args.block, args.out)
    if args.phase == "eval":
        return eval_phase(args.seed, args.out)
    if args.phase in ("twin", "restart", "cam"):
        return cont_phase(args.seed, args.block, args.out, args.phase)
    for seed in args.seeds:
        cell = os.path.join(RESULTS, EXP, f"seed{seed}")

        def fn(seed=seed, cell=cell):
            os.makedirs(cell, exist_ok=True)
            env = dict(os.environ)
            p1 = subprocess.run([sys.executable, __file__, "--phase", "train", "--seed", str(seed), "--block",
                                 str(args.block), "--out", cell], env=env)
            if p1.returncode != -signal.SIGKILL:
                raise RuntimeError(f"training process ended with {p1.returncode}, expected SIGKILL")
            p2 = subprocess.run([sys.executable, __file__, "--phase", "eval", "--seed", str(seed), "--out", cell],
                                env=env)
            if p2.returncode != 0:
                raise RuntimeError(f"fresh evaluation process failed ({p2.returncode})")
            r = json.load(open(os.path.join(cell, "eval.json")))
            r["train_returncode"] = p1.returncode
            # continuation after the restart vs a never-restarted twin (E-B11 step 6)
            for mode in ("twin", "restart", "cam"):
                p = subprocess.run([sys.executable, __file__, "--phase", mode, "--seed", str(seed), "--block",
                                    str(args.block), "--out", cell], env=env)
                if p.returncode != 0:
                    raise RuntimeError(f"continuation phase {mode} failed ({p.returncode})")
            c = {m: json.load(open(os.path.join(cell, f"cont_{m}.json"))) for m in ("twin", "restart", "cam")}
            for m in ("restart", "cam"):
                diff = sorted(k for k in c["twin"]["digests"] if c["twin"]["digests"][k] != c[m]["digests"].get(k))
                r[f"continuation_{m}"] = {"bitwise_equal_to_twin": not diff, "n_entries_differ": len(diff),
                                          "entries_differ": diff[:30], "scores": c[m]["scores"],
                                          "world_kl_minus_twin": c[m]["scores"]["world_kl"] - c["twin"]["scores"]["world_kl"],
                                          "fast_mse_minus_twin": c[m]["scores"]["fast_mse"] - c["twin"]["scores"]["fast_mse"]}
            r["continuation_twin_scores"] = c["twin"]["scores"]
            return r
        m = run_cell(cell, fn)
        if m is not None:
            print(f"[{EXP}] seed{seed}: bitwise {m['all_bitwise']} digest {m['full_digest_equal']} "
                  f"restart==twin {m['continuation_restart']['bitwise_equal_to_twin']} "
                  f"cam==twin {m['continuation_cam']['bitwise_equal_to_twin']} "
                  f"kl init {m['ablations']['initial_parameters']['world_kl']:.4f} restored {m['restored']['world_kl']:.4f}",
                  flush=True)


if __name__ == "__main__":
    main()

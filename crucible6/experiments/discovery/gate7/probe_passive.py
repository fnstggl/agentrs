#!/usr/bin/env python
"""Evaluator-side probe of a candidate passive route in D-F worlds (WS-G7; lead request 2026-12-09; DEVELOPMENT).

Observation from the pilot: the RANDOM arm's held-out primary rate in E-heatmix RISES under the WAIT ablation of
construction actions (APPLY_HEAT, RELEASE; ATTACH / PUSH / ACTIVATE in v2), from 0 to 0.008-0.016. With RELEASE
blocked, the only way an agent can put matter into a cell is to DIE while carrying it (the world drops an agent's
carry on its cell at death). Hypothesis H-DD: those primary firings happen in a cell where a dying agent dropped a
reactant of the primary law.

The probe, per type and random seed (the pilot's random checkpoints; evaluator side only; nothing is trained):
1. EXACT REPLAY of the pilot's `heldout_ablated` evaluation: the same worlds, episodes, engine and action key stream.
   Its per-world primary rates must equal the run record's (a consistency check).
2. A LARGER SAMPLE on the same held-out worlds with fresh probe keys (E = 32 episodes per world), under three
   conditions: unablated; construction -> WAIT (the pilot's ablation); construction + GRASP -> WAIT (nothing can ever
   be carried, so no death drop can deliver matter).

For every world-episode with a primary firing it records the first firing tick and cells, and whether any of those
cells received, at or before that tick, a death drop containing a reactant of the primary law (attribution to H-DD).

    probe_passive.py --families E-heatmix,F-chain3 [--episodes 32] --out <json>
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("gate7_pilot_for_probe", HERE / "gate7_pilot.py")
G = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = G
spec.loader.exec_module(G)


def probe_fn(cfg, policy, T: int, n_laws: int, r: int):
    """Like gate7_pilot.episode_fn (same observation, step, key-split sequence and action map), but returning per tick:
    the cells where law r fired (multi-law co-firing rule of gen.disc.detect), the death drops per cell and species,
    and deaths."""
    from crucible6 import jaxb, schema
    import jax
    import jax.numpy as jnp

    from crucible6.env.observe import observe
    from crucible6.env.public import cell_solid, public_params
    from crucible6.gen.disc.detect import agent_matter_contrib, cofire_sets
    A = cfg.n_agents
    H, W, K = cfg.height, cfg.width, cfg.chemistry.n_species
    shapes = schema.obs_shapes(cfg)
    g0, r0 = 4, 4 + K
    dirs = jnp.asarray(schema.DIRS, jnp.int64)

    def obs_of(p, s):
        return jax.vmap(lambda pp, ss: observe(jnp, cfg, public_params(pp), ss, solid=cell_solid(jnp, cfg, pp, ss)))(p, s)

    def run(policy_params, wp, ws, key, amap):
        B = ws["agent_alive"].shape[0]
        N = B * A
        reac = wp["rx_reactants"][:, r, :].astype(jnp.int64)
        prod = wp["rx_products"][:, r, :].astype(jnp.int64)

        def body(c, t):
            state, hidden, key, first = c
            obs = obs_of(wp, state)
            fo = {k: jnp.reshape(v, (N,) + tuple(shapes[k])) for k, v in obs.items()}
            key, k = jax.random.split(key)
            hidden, action, _, _ = policy.policy_step(policy_params, hidden, fo, first, k)
            act = amap[jnp.reshape(action, (B, A)).astype(jnp.int32)]
            s1, ev = jaxb.batch_step(cfg, wp, state, act)
            dm = (s1["cell_matter"].astype(jnp.int64) - state["cell_matter"].astype(jnp.int64)
                  - agent_matter_contrib(jnp, cfg, state, s1, None))
            fired = jnp.all(dm == (prod - reac)[:, None, None, :], axis=-1)
            for S in cofire_sets(n_laws, r)[1:]:
                dS = sum((wp["rx_products"][:, q, :] - wp["rx_reactants"][:, q, :]).astype(jnp.int64) for q in S)
                live = jnp.all(jnp.stack([ev["rx_cell_count"][:, q] > 0 for q in S]), axis=0)
                fired = fired | (jnp.all(dm == dS[:, None, None, :], axis=-1) & live[:, None, None])
            fired = fired & (ev["rx_cell_count"][:, r] > 0)[:, None, None]
            # death drops (agent_matter_contrib's rule): carry after this tick's GRASP / RELEASE, dropped on the cell
            alive0, alive1 = state["agent_alive"] > 0, s1["agent_alive"] > 0
            a = s1["agent_last_action"].astype(jnp.int64)
            ok = (s1["agent_last_ok"] > 0) & alive0
            ks = jnp.arange(K, dtype=jnp.int64)
            dk = (ok[..., None] & (a[..., None] == r0 + ks)).astype(jnp.int64) - \
                 (ok[..., None] & (a[..., None] == g0 + ks)).astype(jnp.int64)
            carry = state["agent_carry"].astype(jnp.int64) - dk
            died = alive0 & ~alive1
            p1 = s1["agent_pos"].astype(jnp.int64)
            yy, xx = jnp.arange(H), jnp.arange(W)
            at = (p1[..., 0, None, None] == yy[:, None]) & (p1[..., 1, None, None] == xx[None, :])   # [B, A, H, W]
            drop = jnp.sum(at[..., None] * (died[..., None] * carry)[:, :, None, None, :], axis=1) > 0   # [B,H,W,K]
            rec = {"fired": fired, "drop": drop, "died": died}
            return (s1, hidden, key, jnp.zeros((N,), bool)), rec

        c0 = (ws, policy.initial_hidden(N), key, jnp.ones((N,), bool))
        _, rec = jax.lax.scan(body, c0, jnp.arange(int(T), dtype=jnp.int32))
        return rec

    return jax.jit(run)


def analyse(rec, reac_mask, E, Wn):
    """Per world-episode: primary fired?, first tick, H-DD attribution (a death drop of a primary-law reactant in a
    first-firing cell at or before the first firing tick), any death before it."""
    fired = np.asarray(rec["fired"])                     # [T, B, H, W]
    drop = (np.asarray(rec["drop"]) & np.asarray(reac_mask, bool)[None, :, None, None, :]).any(-1)   # [T, B, H, W]
    died = np.asarray(rec["died"])                        # [T, B, A]
    T, B = fired.shape[:2]
    out = []
    for b in range(B):
        ft = np.flatnonzero(fired[:, b].any((1, 2)))
        if not len(ft):
            out.append({"primary": False})
            continue
        t = int(ft[0])
        cells = np.argwhere(fired[t, b])
        dd = any(drop[: t + 1, b, y, x].any() for y, x in cells)
        out.append({"primary": True, "first_tick": t, "cells": cells.tolist(), "death_drop_in_cell": bool(dd),
                    "deaths_before": int(died[: t + 1, b].sum()), "world": int(b % Wn), "episode": int(b // Wn)})
    return out


def cp(k, n):
    from crucible6.discovery.calibration import clopper_pearson
    return [float(v) for v in clopper_pearson(int(k), int(n))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="E-heatmix,F-chain3")
    ap.add_argument("--episodes", type=int, default=32)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--arm", default="random", help="random / frozen use checkpoint 0 (identical at every checkpoint); "
                    "learning arms their FINAL checkpoint (D6-107: ablated rates beside every learner rate)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp

    from crucible6 import schema
    from crucible6.discovery import rollout as RO
    G.bind_root(None)
    t0, c0 = time.time(), time.process_time()
    res = {"schema": "crucible6/gate7-probe-passive/v1", "experiment_id": G.PILOT_ID, "development": True,
           "arm": a.arm, "hypothesis": "H-DD: under the WAIT ablation, primary firings happen in a cell where a dying agent dropped "
                         "a reactant of the primary law", "source_commit": G.P2._git_head(), "types": {}}
    for fam in a.families.split(","):
        _, ws, recs = G.load_pool(fam, "heldout")
        cfg = ws.cfg
        r = int(recs[0]["detector"]["reaction"])
        n_laws = int(recs[0].get("n_reactions", len(recs[0]["laws"])))
        Wn = len(ws)
        amap_id = jnp.arange(schema.n_actions(cfg), dtype=jnp.int32)
        amap_ab = jnp.asarray(G.ablation_map(cfg))
        m2 = np.asarray(G.ablation_map(cfg))
        m2[[schema.a_grasp(cfg, k) for k in range(cfg.chemistry.n_species)]] = schema.A_WAIT
        amap_ab2 = jnp.asarray(m2)
        T = int(cfg.horizon)
        F = {"primary_reaction": r, "n_worlds": Wn, "exact_replay": {}, "sample": {}}
        for s in [int(x) for x in a.seeds.split(",")]:
            st = json.loads((G.run_dir(G.run_id_of(a.arm, fam, s)) / "state.json").read_text())
            ck = st["checkpoints"][0] if a.arm in ("random", "frozen", "wait") else st["checkpoints"][-1]
            blob = Path(ck["path"]).read_bytes()
            assert hashlib.sha256(blob).hexdigest() == ck["checkpoint_sha256"]
            L = G.make_learner(a.arm, cfg, s)
            L.load_checkpoint(blob)
            core = L.fused_core()
            pp = core.policy_params(L.state)
            fn = probe_fn(cfg, core, T, n_laws, r)
            # 1. exact replay of the pilot's heldout_ablated evaluation (E = 4, the pilot's key label)
            E0 = G.EVAL_EPISODES["heldout_ablated"]
            tl = ws.tile(E0)
            P_, S_ = tl.padded()
            key = RO.policy_key(f"crucible6/gate7/eval/{fam}/heldout_ablated/{a.arm}/s{s}")
            rec = jax.device_get(fn(pp, P_, S_, key, amap_ab))
            an = analyse(rec, np.asarray(P_["rx_reactants"][:, r]) > 0, E0, Wn)
            prim = np.asarray([x["primary"] for x in an]).reshape(E0, Wn).mean(0)
            # the pilot's recorded per-world values at the run's last evaluation (identical at every checkpoint)
            ev = None
            for line in open(G.run_dir(G.run_id_of(a.arm, fam, s)) / "run_record.jsonl"):
                rr = json.loads(line)
                if rr["record_type"] == "evaluation":
                    ev = rr
            pw = [w["metrics"]["primary"] for w in ev["per_world"] if w["world_id"].startswith("heldout_ablated|")]
            hits = [x for x in an if x["primary"]]
            F.setdefault("checkpoint_at", {})[str(s)] = int(ck["agent_environment_transitions"])
            F["exact_replay"][str(s)] = {
                "matches_run_record": bool(np.allclose(prim, np.asarray(pw))), "world_episodes": len(an),
                "primary_episodes": len(hits), "death_drop_attributed": sum(x["death_drop_in_cell"] for x in hits),
                "per_firing": [{"world_alias": ws.aliases[x["world"]], **{k: x[k] for k in
                                ("episode", "first_tick", "cells", "death_drop_in_cell", "deaths_before")}}
                               for x in hits]}
            # 2. larger sample, fresh probe keys
            E = int(a.episodes)
            tl = ws.tile(E)
            P_, S_ = tl.padded()
            for cond, amap in (("unablated", amap_id), ("construction_to_wait", amap_ab),
                               ("construction_and_grasp_to_wait", amap_ab2)):
                key = RO.policy_key(f"crucible6/gate7/probe/{fam}/{cond}/{a.arm}/s{s}")
                rec = jax.device_get(fn(pp, P_, S_, key, amap))
                an = analyse(rec, np.asarray(P_["rx_reactants"][:, r]) > 0, E, Wn)
                hits = [x for x in an if x["primary"]]
                per_world = np.zeros(Wn, int)
                for x in hits:
                    per_world[x["world"]] += 1
                d = F["sample"].setdefault(cond, {"world_episodes": 0, "primary_episodes": 0,
                                                  "death_drop_attributed": 0, "per_world_primary_episodes": [0] * Wn})
                d["world_episodes"] += len(an)
                d["primary_episodes"] += len(hits)
                d["death_drop_attributed"] += sum(x["death_drop_in_cell"] for x in hits)
                d["per_world_primary_episodes"] = [int(u + v) for u, v in zip(d["per_world_primary_episodes"],
                                                                             per_world)]
        for cond, d in F["sample"].items():
            d["rate"] = d["primary_episodes"] / max(d["world_episodes"], 1)
            d["rate_ci95"] = cp(d["primary_episodes"], d["world_episodes"])
            d["attributed_fraction"] = (d["death_drop_attributed"] / d["primary_episodes"]
                                        if d["primary_episodes"] else None)
            d["worlds_with_any"] = int(sum(v > 0 for v in d["per_world_primary_episodes"]))
            d["world_aliases_with_any"] = [ws.aliases[w] for w, v in enumerate(d["per_world_primary_episodes"]) if v]
        res["types"][fam] = F
        print(fam, json.dumps({c: {k: d[k] for k in ("world_episodes", "primary_episodes", "death_drop_attributed",
                                                      "worlds_with_any")} for c, d in F["sample"].items()}),
              {s: (v["matches_run_record"], v["primary_episodes"], v["death_drop_attributed"])
               for s, v in F["exact_replay"].items()}, flush=True)
    res.update(cpu_s=time.process_time() - c0, wall_s=time.time() - t0, utc=G.utc())
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

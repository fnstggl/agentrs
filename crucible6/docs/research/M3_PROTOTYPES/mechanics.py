"""M3 prototype: mechanics of the contract v3 DRAFT primitives on the real v2 reference transition (E7 engineering
pieces): (1) range-limited delivery + per-symbol cost; (2) TRANSFER_E conserves energy; (3) pooled PUSH (draft 3.8):
a bonded 2-cell boulder heavier than one agent's push_force moves only when two agents push it in the same tick,
while under v2 sequential PUSH (the real ref step) neither agent alone can move it. Invariants checked throughout.

    cd crucible6 && CUDA_VISIBLE_DEVICES="" taskset -c 104-111 PYTHONPATH=src \
        /workspace/venvs/crucible/bin/python docs/research/M3_PROTOTYPES/mechanics.py
"""
from __future__ import annotations

import copy
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from m3proto import Comm, M3World, Profile  # noqa: E402
from crucible6 import schema  # noqa: E402
from crucible6.config import M2Config  # noqa: E402
from crucible6.gen.handmade import set_bond, tiny_config, tiny_params, tiny_state  # noqa: E402
from crucible6.ref.invariants import invariants  # noqa: E402
from crucible6.ref.step import step as ref_step  # noqa: E402

DIRS = schema.DIRS


def world(n_agents=4, H=12, W=12):
    cfg = tiny_config(H=H, W=W, n_agents=n_agents, n_species=2, n_atoms=2, n_symbols=2,
                      m2=M2Config(law_conditions=False), rad_shift=6, agent_energy_cap=4000)
    P = tiny_params(cfg, [[1, 0], [0, 1]], mu=[10, 10], mass=[1, 50], cond=[1, 1], sun=np.ones((H, W)),
                    terrain_cond=(8, 1, 12), v2={"species_bond_aff": [0, 3]})
    return cfg, P


# ---------------------------------------------------------------------------------------------- pooled PUSH (3.8)
def flood(B, f, N):
    H, W = B.shape[:2]
    M = np.zeros((H, W), bool)
    M[f] = True
    for _ in range(N):
        D = M.copy()
        D[:, :-1] |= M[:, 1:] & (B[:, :-1, 0] > 0)
        D[:, 1:] |= M[:, :-1] & (B[:, :-1, 0] > 0)
        D[:-1, :] |= M[1:, :] & (B[:-1, :, 1] > 0)
        D[1:, :] |= M[:-1, :] & (B[:-1, :, 1] > 0)
        M = D
    return M


def shift(a, d, fill):
    out = np.full_like(a, fill)
    dy, dx = d
    H, W = a.shape[:2]
    out[max(dy, 0):H + min(dy, 0), max(dx, 0):W + min(dx, 0)] = a[max(-dy, 0):H - max(dy, 0), max(-dx, 0):W - max(dx, 0)]
    return out


def resolve_pooled(cfg, P, st, intents):
    """Draft 3.8 step 2b on a copy of st: intents = [(agent, front cell, dir)] in agent order. Returns (st', ok)."""
    st = copy.deepcopy(st)
    m2 = cfg.m2
    ok = {i: 0 for i, _, _ in intents}
    done = set()
    mass_k = P["species_mass"].astype(np.int64)
    for i, f, d in intents:
        if i in done:
            continue
        C = flood(st["cell_bond"], f, m2.push_max_cells)
        group = [j for j, fj, dj in intents if j not in done and dj == d and C[fj]]
        done.update(group)
        if C.sum() > m2.push_max_cells or not (st["cell_matter"][f].sum() > 0):
            continue
        mass = int((st["cell_matter"][C].astype(np.int64) @ mass_k).sum())
        dy, dx = DIRS[d]
        pos = [tuple(p) for j, p in enumerate(st["agent_pos"]) if st["agent_alive"][j]]
        good = mass <= len(group) * m2.push_force and not any(C[p] for p in pos)
        deg = (st["cell_bond"][:, :, 0] + st["cell_bond"][:, :, 1]).astype(int)
        deg[:, 1:] += st["cell_bond"][:, :-1, 0]
        deg[1:, :] += st["cell_bond"][:-1, :, 1]
        for cy, cx in zip(*np.nonzero(C)):
            ty, tx = cy + dy, cx + dx
            if not (0 <= ty < cfg.height and 0 <= tx < cfg.width) or st["cell_terrain"][ty, tx] == schema.TERRAIN_ROCK:
                good = False
            elif not C[ty, tx] and (st["cell_matter"][ty, tx].sum() > 0 or deg[ty, tx] > 0 or (ty, tx) in pos
                                    or st["cell_excite"][ty, tx] != 0):
                good = False
        share = 1 + (mass >> (m2.push_mass_shift + int(np.ceil(np.log2(len(group))))))
        if good and all(st["agent_energy"][j] >= share for j in group):
            for j in group:
                st["agent_energy"][j] -= share
                st["cell_heat"][tuple(st["agent_pos"][j])] += share
                ok[j] = 1
            Cd = shift(C, (dy, dx), False)
            vac = C & ~Cd
            for name in ("cell_matter", "cell_bond", "cell_excite", "cell_mark"):
                a = st[name]
                Cx = C[..., None] if a.ndim == 3 else C
                moved = shift(np.where(Cx, a, 0), (dy, dx), 0)
                Cdx = Cd[..., None] if a.ndim == 3 else Cd
                vx = vac[..., None] if a.ndim == 3 else vac
                st[name] = np.where(Cdx, moved, np.where(vx, 0, a)).astype(a.dtype)
    return st, ok


def boulder_state(cfg):
    H, W = cfg.height, cfg.width
    matter = np.zeros((H, W, 2), np.int32)
    matter[5, 5, 1] = matter[6, 5, 1] = 12                      # 2 cells x 12 units x mass 50 = 1200 > 800
    st = tiny_state(cfg, matter=matter, heat=np.full((H, W), 64),
                    agents=[{"pos": (5, 4), "dir": 1, "energy": 1000}, {"pos": (6, 4), "dir": 1, "energy": 1000}])
    set_bond(st, (5, 5), (6, 5), 1)
    return st


def main():
    out = {}
    # (1) delivery range and cost
    cfg, P = world(n_agents=4)
    st = tiny_state(cfg, heat=np.full((12, 12), 64), agents=[{"pos": (5, 5), "dir": 0, "energy": 500},
                                                            {"pos": (5, 8), "dir": 0, "energy": 500},
                                                            {"pos": (9, 9), "dir": 0, "energy": 500},
                                                            {"pos": (0, 0), "dir": 0, "energy": 500}])
    w = M3World(cfg, P, st, Comm(bandwidth=2, alphabet=4, comm_range=4, utter_cost=1), [Profile()] * 4)
    e0 = int(w.st["agent_energy"][0])
    w.tick([0, 0, 0, 0], [[3, 1], [0, 0], [0, 0], [0, 0]])
    rec = sorted(j for j, msgs in w.inbox.items() if msgs)
    out["delivery"] = {"receivers_within_range_4": rec, "expected": [1, 2], "ok": rec == [1, 2],
                       "speaker_cost": e0 - int(w.st["agent_energy"][0]) - 1, "expected_cost": 2,
                       "invariant_failures": w.inv_fail}
    # (2) TRANSFER_E
    cfg2, P2 = world(n_agents=2)
    st2 = tiny_state(cfg2, heat=np.full((12, 12), 64), agents=[{"pos": (5, 5), "dir": 1, "energy": 500},
                                                               {"pos": (5, 6), "dir": 3, "energy": 100}])
    w2 = M3World(cfg2, P2, st2, Comm(), [Profile()] * 2)
    w2.tick([0, 0], transfers=[(0, 16)])
    out["transfer_energy"] = {"giver": int(w2.st["agent_energy"][0]), "receiver": int(w2.st["agent_energy"][1]),
                              "expected": [500 - 16 - 1, 100 + 16 - 1], "invariant_failures": w2.inv_fail}
    # (3) pooled PUSH vs v2 sequential PUSH
    cfg3, P3 = world(n_agents=2)
    s0 = boulder_state(cfg3)
    push = schema.a_push(cfg3)
    seq, _ = ref_step(cfg3, P3, s0, np.array([push, push]))     # v2: each agent alone, in agent order
    single, ok1 = resolve_pooled(cfg3, P3, s0, [(0, (5, 5), 1)])
    pooled, ok2 = resolve_pooled(cfg3, P3, s0, [(0, (5, 5), 1), (1, (6, 5), 1)])
    pooled_next, _ = ref_step(cfg3, P3, pooled, np.array([0, 0]))
    where = lambda s: [tuple(map(int, c)) for c in np.argwhere(s["cell_matter"][:, :, 1] > 0)]   # noqa: E731
    out["pooled_push"] = {
        "boulder_mass": 1200, "push_force_per_agent": cfg3.m2.push_force,
        "v2_sequential_both_push_ok": seq["agent_last_ok"].tolist(), "v2_sequential_boulder_at": where(seq),
        "pooled_single_ok": ok1, "pooled_single_boulder_at": where(single),
        "pooled_two_ok": ok2, "pooled_two_boulder_at": where(pooled),
        "pooled_two_bond_moved": int(pooled["cell_bond"][5, 6, 1]),
        "invariants_after_pooled_step": invariants(cfg3, P3, s0, pooled_next)["ok"],
        "work_per_agent": 1 + (1200 >> (cfg3.m2.push_mass_shift + 1))}
    with open(os.path.join(HERE, "mechanics_results.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()

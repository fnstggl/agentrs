"""Law statistics of the 512 L1 training worlds (read-only from the shared pool cache)."""
import json, sys, itertools, collections
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts")
import l1_common as C
from crucible6.env.pool import WorldPool
from crucible6.gen.admission import obtainable_species
from crucible6 import schema

cfg = C.CFG
pool = WorldPool._load(cfg, Path("/workspace/crucible6-runs/pools"), "b5cc602faaf695d269a9c4cb")
assert pool is not None and len(pool) == 512
K = cfg.chemistry.n_species
RC, BC = cfg.react_cost, cfg.basal_cost

def first_applicable(p, carry, energy):
    for r in range(p["rx_reactants"].shape[0]):
        c = int(p["rx_catalyst"][r])
        if np.all(carry >= p["rx_reactants"][r]) and (c == -1 or carry[c] >= 1) and energy + int(p["rx_delta_e"][r]) >= 0:
            return r
    return None

stats = collections.Counter()
sat = []
cyc_gain = []
for p, s0 in zip(pool.params, pool.states):
    R = p["rx_reactants"].shape[0]
    have = obtainable_species(cfg, p, s0)
    present = s0["cell_matter"].reshape(-1, K).sum(0) > 0
    for i in range(p["src_species"].shape[0]):
        if s0["cell_terrain"][p["src_y"][i], p["src_x"][i]] != schema.TERRAIN_ROCK:
            present[p["src_species"][i]] = True
    de = p["rx_delta_e"].astype(int)
    observable = [r for r in range(R) if np.all(have[p["rx_reactants"][r] > 0]) and
                  (p["rx_catalyst"][r] == -1 or have[p["rx_catalyst"][r]]) and de[r] > RC + BC]
    # directly graspable (reactants + catalyst present in deposits/sources at t=0)
    direct = [r for r in observable if np.all(present[p["rx_reactants"][r] > 0]) and
              (p["rx_catalyst"][r] == -1 or present[p["rx_catalyst"][r]])]
    selectable, two_species = [], []
    for r in observable:
        carry = p["rx_reactants"][r].astype(int).copy()
        if p["rx_catalyst"][r] >= 0:
            carry[p["rx_catalyst"][r]] += 1
        if first_applicable(p, carry, 300) == r:
            selectable.append(r)
        nspec = np.count_nonzero(p["rx_reactants"][r]) + (1 if p["rx_catalyst"][r] >= 0 else 0)
        if nspec >= 2:
            two_species.append(r)
        sat.append(de[r] - RC - BC > 32)
    sel_direct = [r for r in selectable if r in direct]
    sel_single = [r for r in sel_direct if np.count_nonzero(p["rx_reactants"][r]) == 1 and p["rx_catalyst"][r] < 0]
    stats["worlds"] += 1
    stats["has_observable"] += bool(observable)
    stats["has_selectable_observable"] += bool(selectable)
    stats["has_selectable_direct"] += bool(sel_direct)
    stats["has_selectable_direct_single_species"] += bool(sel_single)
    stats["observable_total"] += len(observable)
    stats["observable_masked"] += len(observable) - len(selectable)
    stats["observable_needs_2_species"] += len(two_species)
    stats["all_observable_need_2_species"] += bool(observable) and len(two_species) == len(observable)
    # REACT-only cycles from small carries of present species: gross positive per-tick denergy vs net
    best = None
    pres = np.flatnonzero(present)
    starts = [(k,) for k in pres] + [(k, k) for k in pres] + list(itertools.combinations(pres, 2))
    for st in starts:
        carry = np.zeros(K, int)
        for k in st:
            carry[k] += 1
        seen = {}
        e = 300
        traj = []
        for step in range(30):
            key = tuple(carry)
            if key in seen:
                cyc = traj[seen[key]:]
                if cyc:
                    gross = sum(max(0, d - RC - BC) for d in cyc)
                    net = sum(cyc) - len(cyc) * (RC + BC)
                    if gross > 0 and (best is None or gross / len(cyc) > best[0]):
                        best = (gross / len(cyc), net / len(cyc), len(cyc))
                break
            seen[key] = len(traj)
            r = first_applicable(p, carry, e)
            if r is None:
                break
            carry = carry - p["rx_reactants"][r] + p["rx_products"][r]
            traj.append(int(de[r]))
    if best:
        stats["has_react_cycle_with_gross_gain"] += 1
        cyc_gain.append(best)
out = dict(stats)
out["frac_observable_saturating_denergy_clip"] = float(np.mean(sat))
if cyc_gain:
    g = np.array(cyc_gain)
    out["cycle_gross_gain_per_tick_quantiles"] = np.percentile(g[:, 0], [0, 25, 50, 75, 100]).round(2).tolist()
    out["cycle_net_per_tick_quantiles"] = np.percentile(g[:, 1], [0, 25, 50, 75, 100]).round(2).tolist()
    out["cycle_len_hist"] = dict(collections.Counter(int(x) for x in g[:, 2]))
print(json.dumps(out, indent=1))

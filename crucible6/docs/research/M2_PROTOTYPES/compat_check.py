"""M2 prototype check: the v2 tick order reduces to v1 exactly (contract v2 section 3.9).

Generated v1 worlds (crucible6.gen) run with random v1 actions through crucible6.ref.step (v1) and through the v2
prototype tick (m2world.step) with (a) every M2 toggle off and (b) every toggle on but zero v2 params (no bondable,
excitable or inhibitory species) and v2 action ids never used: every v1 state field must be bit-identical each tick.

    cd crucible6 && CUDA_VISIBLE_DEVICES="" taskset -c 104-111 PYTHONPATH=src \
        /workspace/venvs/crucible/bin/python docs/research/M2_PROTOTYPES/compat_check.py
"""
from __future__ import annotations

import json
import os

import numpy as np

import m2world as mw
from crucible6 import gen, schema
from crucible6.config import WorldConfig
from crucible6.ref.step import step as ref_step

HERE = os.path.dirname(os.path.abspath(__file__))


def to_proto(wc: WorldConfig, on: bool) -> mw.Cfg:
    return mw.Cfg(H=wc.height, W=wc.width, A=wc.n_agents, K=wc.chemistry.n_species, NA=wc.chemistry.n_atoms,
                  n_symbols=wc.n_symbols, solid_mass=wc.solid_mass, rad_shift=wc.rad_shift, cond_shift=wc.cond_shift,
                  mobility_shift=wc.mobility_shift, basal_cost=wc.basal_cost, carry_cap=wc.carry_cap,
                  grasp_units=wc.grasp_units, heat_units=wc.heat_units, agent_energy_cap=wc.agent_energy_cap,
                  move_cost=wc.move_cost, turn_cost=wc.turn_cost, grasp_cost=wc.grasp_cost,
                  release_cost=wc.release_cost, react_cost=wc.react_cost, heat_cost=wc.heat_cost,
                  emit_cost=wc.emit_cost, bonds=on, push=on, excitation=on, ex_chem=on, marks=on)


def v2_params(p, K, R):
    q = dict(p)
    q.update({"species_bond_aff": np.zeros(K, np.int32), "species_excit": np.zeros(K, np.int32),
              "species_inhib": np.zeros(K, np.int32), "species_econd": np.zeros(K, np.int32),
              "rx_ex_drop": np.zeros(R, np.int32), "bond_threshold": 4, "bond_melt_heat": 300, "ex_min": 3,
              "ih_min": 3, "ex_threshold": 2, "ex_refractory": 2, "ex_energy": 2, "ex_fire_heat": 250,
              "econd_min": 99})
    return q


def main():
    out = {}
    for on in (False, True):
        n_ticks = n_worlds = 0
        mism = []
        for seed in range(6):
            wc = WorldConfig(height=16, width=16, n_agents=4)
            p = gen.generate(wc, seed)
            s_ref = gen.initial_state(wc, p, seed)
            cfg = to_proto(wc, on)
            P = v2_params(p, cfg.K, p["rx_reactants"].shape[0])
            s_v2 = dict(s_ref)
            s_v2.update({"cell_bond": np.zeros((cfg.H, cfg.W, 2), np.int32),
                         "cell_excite": np.zeros((cfg.H, cfg.W), np.int32),
                         "cell_mark": np.zeros((cfg.H, cfg.W), np.int32)})
            rng = np.random.default_rng(seed)
            for t in range(300):
                acts = rng.integers(0, schema.n_actions(wc), wc.n_agents)
                s_ref, _ = ref_step(wc, p, s_ref, acts)
                s_v2, _ = mw.step(cfg, P, s_v2, acts)
                for name, _, _ in schema.state_fields(wc):
                    if not np.array_equal(np.asarray(s_ref[name]), np.asarray(s_v2[name])):
                        mism.append((seed, t, name))
                n_ticks += 1
            n_worlds += 1
        out["toggles_on_zero_v2_params" if on else "toggles_off"] = {"worlds": n_worlds, "ticks": n_ticks,
                                                                    "mismatches": mism[:10], "n_mismatch": len(mism)}
    print(json.dumps(out, indent=1))
    with open(os.path.join(HERE, "compat_results.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()

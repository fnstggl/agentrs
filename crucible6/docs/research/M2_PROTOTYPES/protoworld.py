"""Hand-made params for the M2 prototype worlds (Track D diagnostics; a generated world would draw these, hidden).

Species (6):  0 E  excitable (excit 3), glue-able (aff 3)      1 I  inhibitor (inhib 3), aff 1
              2 X  reactant                                    3 Y  reactant
              4 Z  product (mobile 2)                          5 G  inert glue (aff 3), not excitable
Atoms (3): alpha, beta, gamma.  E = a, I = b, X = c, Y = a c, Z = a c c, G = b b  (X + Y -> Z conserves atoms).
Reaction r0: X + Y -> Z, activation 100 (above the ~64-80 ambient heat of a sun=1 world), rx_ex_drop 95: it runs
only in an excited cell. delta_e = mu_X + mu_Y - mu_Z = 8 (exothermic).
"""
from __future__ import annotations

import numpy as np

import m2world as mw

E, I, X, Y, Z, G = range(6)


def params(cfg: mw.Cfg, ex_refractory: int = 2) -> dict:
    H, W, K = cfg.H, cfg.W, cfg.K
    comp = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 0, 2], [0, 2, 0]], np.int32)
    mu = np.array([10, 8, 12, 30, 34, 20], np.int32)
    reac = np.zeros((1, K), np.int32)
    reac[0, X] = 1
    reac[0, Y] = 1
    prod = np.zeros((1, K), np.int32)
    prod[0, Z] = 1
    assert (reac @ comp == prod @ comp).all()
    return {
        "seed": np.uint32(7),
        "species_comp": comp, "species_mu": mu,
        "species_mass": np.array([1, 1, 2, 3, 5, 4], np.int32),
        "species_cond": np.ones(K, np.int32),
        "species_mobility": np.array([0, 0, 0, 0, 2, 0], np.int32),
        "rx_reactants": reac, "rx_products": prod,
        "rx_activation": np.array([100], np.int32), "rx_catalyst": np.array([-1], np.int32),
        "rx_delta_e": (reac @ mu - prod @ mu).astype(np.int32),
        "terrain_cond": np.array([8, 1, 12], np.int32),
        "sun": np.ones((H, W), np.int32),
        # v2 (hidden)
        "species_bond_aff": np.array([3, 1, 0, 0, 0, 3], np.int32),
        "species_excit": np.array([3, 0, 0, 0, 0, 0], np.int32),
        "species_inhib": np.array([0, 3, 0, 0, 0, 0], np.int32),
        "species_econd": np.zeros(K, np.int32),
        "rx_ex_drop": np.array([95], np.int32),
        "bond_threshold": 4, "bond_melt_heat": 300, "ex_min": 3, "ih_min": 3, "ex_threshold": 2,
        "ex_refractory": ex_refractory, "ex_energy": 2, "ex_fire_heat": 250, "econd_min": 99,
    }


WIRE = {E: 1}               # an excitable conductor cell
INHIB = {E: 1, I: 1}         # an excitable cell whose output is inhibitory


def chain(cells, s=2):
    return [(a, b, s) for a, b in zip(cells, cells[1:])]

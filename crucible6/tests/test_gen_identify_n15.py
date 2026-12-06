"""N15 / V4-9: the identifiability gate's extended trial library (neighbour-cell loading, bonded configurations,
excitation, neighbour heat, amounts, heat profiles). Part 1 is the N13 library unchanged (so every world N13 admitted
stays admitted); part 2 uses learner actions only, within T_id / E_id; reports carry counts and trial kinds only;
the selected trials really separate the alternatives; bank-equivalent alternatives stay excluded."""
import numpy as np
import pytest

from crucible6 import gen, law, ref, schema
from crucible6.gen import identify, schema4
from crucible6.gen.families4 import FAMILIES4, family_config
from crucible6.law import lang
from crucible6.law.evaluate import eval_tree
from crucible6.law.generator import _bank_args, probe_bank

REG_SEED, MIX_SEED = 2104771307, 1424120785       # dev seeds (gate-dev/smoke) passing with part-2 trials


def world(name, seed):
    cfg = family_config(name)
    p = gen.generate(cfg, seed)
    return cfg, p, gen.initial_state(cfg, p, seed)


def n13_library(cfg, params, programs, n_sites):
    """The N13 trial library (c6/cd4 2ad2a57c0), written again."""
    K = cfg.chemistry.n_species
    regs = sorted({k for prog in programs for k, _ in law.reads(prog, K)})
    sparks = (False, True) if (cfg.m2.excitation and cfg.m2.ex_chem) else (False,)
    return [{"site": si, "preheat": ph, "regulator": reg, "spark": sp}
            for reg in [None] + regs for sp in sparks for ph in (0, 8, 20) for si in range(n_sites)]


def n13_plan(cfg, params, r, trial):
    """The N13 plan, written again."""
    reac, prod = np.asarray(params["rx_reactants"])[r], np.asarray(params["rx_products"])[r]
    cat = int(np.asarray(params["rx_catalyst"])[r])
    heat = schema.a_heat(cfg)
    extra = (1 if cat != -1 else 0) + (2 if trial["regulator"] is not None else 0)
    sets = max(1, min(3, (cfg.carry_cap - extra) // max(1, int(reac.sum()))))
    kit, acts = {}, [heat] * trial["preheat"]
    for k in range(cfg.chemistry.n_species):
        for _ in range(int(reac[k]) * sets):
            kit[k] = kit.get(k, 0) + 1
            acts.append(schema.a_release(cfg, k))
    if cat != -1:
        kit[cat] = kit.get(cat, 0) + 1
        acts.append(schema.a_release(cfg, cat))
    if trial["regulator"] is not None:
        kit[trial["regulator"]] = kit.get(trial["regulator"], 0) + 2
        acts += [schema.a_release(cfg, trial["regulator"])] * 2
    if trial["spark"]:
        acts.append(schema.a_activate(cfg))
    meas = schema4.a_measure(cfg, 1 + int(np.argmax(prod)))
    while len(acts) < 48:
        acts.append(meas if (len(acts) % 2 or len(acts) == 47) else heat)
    return kit, acts[:48]


@pytest.mark.parametrize("name", FAMILIES4)
def test_part_one_is_the_n13_library_with_the_n13_plans(name):
    for seed in (1, 2):
        cfg, p, s0 = world(name, seed)
        warm = identify.warm_state(cfg, p, s0)
        sites = identify.lab_sites(cfg, p, warm)
        for r in identify.targets(cfg, p):
            alts, lib, sites_ext, bench = identify.trial_library(cfg, p, r, 4, warm, sites)
            assert sites_ext[:len(sites)] == sites
            old = n13_library(cfg, p, [p["rx_cond"][r]] + alts, len(sites))
            assert lib[:len(old)] == old and len(lib) > len(old)
            for t in old:
                assert identify.plan(cfg, p, r, t) == n13_plan(cfg, p, r, t)


def _tree_reading(K, field):
    return lang.encode((lang.LT, 0, ((lang.READ, field, ()), (lang.CONST, 3, ()))), 8)


def test_part_two_covers_every_quantity_a_candidate_reads():
    cfg, p, s0 = world("M4-mixed", 1)
    K = cfg.chemistry.n_species
    progs = [_tree_reading(K, lang.field_index("matter", K, 2, True)), _tree_reading(K, lang.field_index("bond", K)),
             _tree_reading(K, lang.field_index("excite", K)), _tree_reading(K, lang.field_index("heat", K, 0, True)),
             _tree_reading(K, lang.field_index("matter", K, 4, False))]
    lib = identify.trials(cfg, p, 0, progs, 3, bench=1)
    kinds = {identify.trial_kind(t) for t in lib}
    assert {"neighbour_load", "bonded_neighbour", "lab_amount_spark", "neighbour_spark", "neighbour_heat",
            "lab_amount", "heat_profile", "fast_ramp", "cooling"} <= kinds
    assert {t["regulator"] for t in lib if identify.trial_kind(t) == "neighbour_load"} == {2}
    no_bench = {identify.trial_kind(t) for t in identify.trials(cfg, p, 0, progs, 3, bench=None)}
    assert not no_bench & {"neighbour_load", "bonded_neighbour", "neighbour_spark", "neighbour_heat"}
    thermal_cfg = family_config("M4-thermal")                     # bonds on, excitation off
    lib_t = identify.trials(thermal_cfg, p, 0, progs, 3, bench=1)
    assert not {identify.trial_kind(t) for t in lib_t} & {"neighbour_spark", "lab_amount_spark"}


ALLOWED = {"WAIT", "MOVE", "TURN_L", "TURN_R", "RELEASE", "APPLY_HEAT", "ATTACH", "ACTIVATE", "MEASURE"}


@pytest.mark.parametrize("name", FAMILIES4)
def test_every_trial_is_learner_actions_within_the_budget(name):
    cfg, p, s0 = world(name, 3)
    warm = identify.warm_state(cfg, p, s0)
    sites = identify.lab_sites(cfg, p, warm)
    for r in identify.targets(cfg, p):
        _, lib, _, _ = identify.trial_library(cfg, p, r, 4, warm, sites)
        for t in lib:
            kit, acts = identify.plan(cfg, p, r, t)
            assert len(acts) == identify.TRIAL_TICKS
            assert {schema4.decode(cfg, a)[0] for a in acts} <= ALLOWED
            assert all(n > 0 for n in kit.values())
    assert cfg.m4.ident_ticks // identify.TRIAL_TICKS == 4


def test_neighbour_and_bonded_plans_build_what_they_say():
    cfg, p, s0 = world("M4-mixed", MIX_SEED)
    warm = identify.warm_state(cfg, p, s0)
    sites, bench = identify.bench_sites(cfg, p, warm, identify.lab_sites(cfg, p, warm))
    assert bench is not None
    (py, px), d, (ly, lx) = sites[bench]
    ld = (d + 3) % 4
    nb = (ly + schema.DIRS[ld][0], lx + schema.DIRS[ld][1])
    r = identify.targets(cfg, p)[0]
    b = int(np.argmax(p["species_bond_aff"]))
    for trial in ({"site": bench, "preheat": 0, "regulator": b, "amount": 3, "where": "nbr"},
                  {"site": bench, "preheat": 0, "regulator": b, "amount": 3, "where": "nbr", "bond": True}):
        kit, acts = identify.plan(cfg, p, r, trial)
        s = identify.lab_state(cfg, p, warm, sites[bench], kit)
        s0_ = s
        n_setup = acts.index(schema4.a_measure(cfg, 1 + int(np.argmax(p["rx_products"][r]))))
        attached = 0
        for a0 in acts[:n_setup]:
            a = np.zeros(cfg.n_agents, np.int32)
            a[0] = a0
            s, ev = ref.step(cfg, p, s, a, utter=np.zeros((cfg.n_agents, 2), np.int32))
            assert ref.invariants(cfg, p, s0_, s)["ok"]
            if a0 == schema.a_attach(cfg, 0):
                assert tuple(ev["act_front"][0]) == (ly, lx)                            # the L - NB edge
                if ev["ok"][0]:
                    attached += 1
                    assert s["cell_bond"][min(ly, nb[0]), min(lx, nb[1]), 0 if nb[0] == ly else 1] >= 1
        assert tuple(s["agent_pos"][0]) == (py, px) and int(s["agent_dir"][0]) == d    # back at P facing L
        assert s["cell_matter"][nb][b] >= 1                                              # NB was loaded
        if trial.get("bond"):
            assert attached >= 1                                                         # this world bonds


@pytest.mark.parametrize("name,seed", [("M4-regulatory", REG_SEED), ("M4-mixed", MIX_SEED)])
def test_selected_trials_separate_and_reports_carry_counts_only(name, seed):
    cfg, p, s0 = world(name, seed)
    rep = identify.identifiable(cfg, p, s0)
    assert rep["ok"]
    warm = identify.warm_state(cfg, p, s0)
    sites = identify.lab_sites(cfg, p, warm)
    K = cfg.chemistry.n_species
    bank = probe_bank(K, *_bank_args(cfg)).astype(np.int64)
    for t in rep["targets"]:
        assert set(t["trials"][0]) == {"index", "kind", "separated"}
        assert t["ticks"] <= cfg.m4.ident_ticks and t["energy"] <= cfg.m4.ident_energy
        assert sum(x["separated"] for x in t["trials"]) == 4
        assert any(x["kind"] in ("neighbour_load", "bonded_neighbour") for x in t["trials"])
        r = t["target"]
        alts, lib, sites_ext, _ = identify.trial_library(cfg, p, r, 4, warm, sites)
        sep = set()
        for x in t["trials"]:
            trial = lib[x["index"]]
            kit, acts = identify.plan(cfg, p, r, trial)
            lab = identify.lab_state(cfg, p, warm, sites_ext[trial["site"]], kit)
            truth = identify.run(cfg, p, lab, acts)[0]
            sep |= {j for j, a in enumerate(alts) if identify.run(cfg, identify.with_program(p, r, a), lab, acts)[0] != truth}
        assert sep == set(range(4))
        vals = {eval_tree(law.decode(p["rx_cond"][r], K), bank).tobytes()}       # soundness: no bank-equivalent
        for a in alts:                                                          # alternative is ever drawn
            v = eval_tree(law.decode(a, K), bank).tobytes()
            assert v not in vals
            vals.add(v)
    text = str(rep)
    assert "rx_cond" not in text and "regulator" not in text and "heat <" not in text

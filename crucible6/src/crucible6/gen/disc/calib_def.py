"""Learnability calibration of the discovery families D-F (WS-FAM; RECOVERY_DIRECTIVE 9; DISCOVERY_DIRECTIVE Part III
14). EVALUATOR SIDE ONLY; DEVELOPMENT DATA ONLY.

The five calibration questions of ``discovery.calibration`` (A-C), extended for constructed artifacts:

1. possible -- the privileged plan (build, then use) succeeds with relaxed resources (energy at the cap, 4x horizon);
2. reachable from state0 -- the same plan from the real start; its control (construction actions replaced by WAIT)
   and the type's NO-ARTIFACT controls (``record["controls"]``) do not manifest;
2b. functional -- the privileged plan's artifact passes the D6-21 removal + matched-placebo test
   (``family_d.functional_check`` / ``functional.verify``), a property of the WORLD (feasibility reference);
3. observable -- the observation-only reference experimenter (v5 fields only) with the type's construction
   protocol perceives a consequence that the evaluator confirms (relaxed resources, and in one life);
4. identifiable -- the protocol's learner-visible observation stream differs between the true world and each
   alternative-hypothesis world (another species in a role, another threshold / bond degree);
5. discoverable within budget -- random-policy null references from batched jaxb rollouts: the per-world-episode
   rate of each STAGE event and of the primary manifestation from state0 (OBSERVED rates), and, separately, the
   conditional rates from the privileged plan's staged states multiplied into an OPTIMISTIC chained estimate (the
   staged states carry the privileged agent's position, energy and time, so the product is an upper estimate of the
   random success rate). The two are never mixed: the "best estimate" uses the observed rate when any event
   occurred.

Labels: the privileged controller ("privileged-feasibility-reference") and the observation-only controller
("observation-only-reference") are FEASIBILITY REFERENCES, never evidence of discovery. Random-policy rates are NULL
REFERENCES, not learner results.
"""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np

from ...discovery import calibration as CAL
from . import common as C

DEF_SCHEMA = "crucible6/disc-calibration-def/v1"
STAGES_D = {"hearth": ("start", "kit", "built", "lit"), "vessel": ("start", "kit", "built")}
EVENTS_D = {"hearth": ("grasp_fuel", "carry_bed", "bed_built", "lit_any", "bed_lit", "processed"),
            "vessel": ("grasp_glue", "bond_any", "x_bonded", "x_bonded_kb", "processed")}
CHAIN_D = {"hearth": [("carry_bed", "start"), ("bed_built", "kit"), ("processed", "built")],
           "vessel": [("grasp_glue", "start"), ("x_bonded", "kit"), ("processed", "built")]}


def protocols_of(rec) -> tuple:
    return {"hearth": ("bed",), "vessel": ("bond",)}.get(rec["mtype"], ("react", "heat", "mix"))


# ------------------------------------------------------------------------------------------------ alternatives
def alternatives_d(world, n_alt_species: int = 3) -> list[dict]:
    """Alternative hypotheses about the hidden laws of a family D world (evaluator-side), each (name, kind, params):
    hearth: another present species as the bed fuel (law 0 reactant) or as the processed species (law 1 reactant);
    process threshold T_X + {-32, -16, -8, +8, +16, +32}; bed threshold T_B +- {4, 8}.
    vessel: another present species as X; the bond degree needed k_b' in {1, 2, 3} other than k_b; another species
    as the glue (the glue's drawn bond affinity moved to it)."""
    from ... import rng
    from ..draws import Draws
    from .family_d import vessel_condition
    cfg, p, s0, rec = world.cfg, world.params, world.state0, world.record
    K = cfg.chemistry.n_species
    present = [k for k in range(K) if int(np.asarray(s0["cell_matter"])[:, :, k].sum()) > 0]
    d = Draws(world.seed_used, rng.STREAM_GEN, C.PH_DEF_ALT)
    roles = rec["roles"]
    out = []

    def copy():
        return {kk: np.array(v, copy=True) for kk, v in p.items()}

    def swap_reactant(q, r, cur, k):
        reac = np.asarray(q["rx_reactants"][r]).copy()
        reac[k], reac[cur] = reac[cur], 0
        q["rx_reactants"][r] = reac

    ir = int(rec["artifact"]["outcome"]["reaction"])          # the process / vessel law's index
    if rec["mtype"] == "hearth":
        for role, r in (("B", 0), ("X", ir)):
            cur = int(roles[role])
            cand = [k for k in present if k not in (int(roles["B"]), int(roles["X"]))]
            for i in d.sample(len(cand), n_alt_species):
                q = copy()
                swap_reactant(q, r, cur, cand[i])
                out.append({"name": f"{role}->{cand[i]}", "kind": "role", "params": q})
        for r, name, deltas in ((ir, "T_X", (-32, -16, -8, 8, 16, 32)), (0, "T_B", (-8, -4, 4, 8))):
            for delta in deltas:
                q = copy()
                q["rx_activation"][r] = max(0, int(q["rx_activation"][r]) + delta)
                out.append({"name": f"{name}{delta:+d}", "kind": "threshold", "delta": delta, "params": q})
    elif rec["mtype"] == "vessel":
        cur = int(roles["X"])
        cand = [k for k in present if k not in (cur, int(roles["G"]))]
        for i in d.sample(len(cand), n_alt_species):
            q = copy()
            swap_reactant(q, ir, cur, cand[i])
            out.append({"name": f"X->{cand[i]}", "kind": "role", "params": q})
        kb = int(rec["hidden_parameters"]["bond_degree_needed"])
        for kb2 in (1, 2, 3):
            if kb2 != kb:
                q = copy()
                q["rx_cond"][ir] = vessel_condition(cfg, kb2)
                out.append({"name": f"k_b={kb2}", "kind": "threshold", "delta": kb2 - kb, "params": q})
        G = int(roles["G"])
        cand = [k for k in present if k not in (G, cur)]
        for i in d.sample(len(cand), n_alt_species):
            q = copy()
            a = np.asarray(q["species_bond_aff"]).copy()
            a[cand[i]], a[G] = a[G], a[cand[i]]
            q["species_bond_aff"] = a
            out.append({"name": f"G->{cand[i]}", "kind": "role", "params": q})
    return out


def _obs_stream(cfg, params, state0, rec, slot, protocols) -> tuple:
    """The experimenter's learner-visible observation stream (hashed) and result. With a glue test in the protocol
    the experimenter does not stop at its first claim (the glue tests run after the construction experiment)."""
    from . import controllers as CT
    ex = CT.ObsExperimenter(cfg, params, state0, rec, slot, protocols=protocols, energy=cfg.agent_energy_cap,
                            horizon=4 * cfg.horizon, stop_on_first="glue" not in protocols)
    h = hashlib.sha256()
    orig = ex.run.step

    def step(a):
        out = orig(a)
        o = CT.learner_obs(cfg, params, ex.run.s)
        h.update(np.asarray(o["grid"][slot]).tobytes())
        h.update(np.asarray(o["vec"][slot]).tobytes())
        return out
    ex.run.step = step
    res = ex.experiment()                      # the stream is hashed while the experiment runs
    return h.hexdigest(), res


def identification_protocols(rec) -> tuple:
    """The protocol used for identifiability: the type's protocol, followed for construction (bond) types by glue
    tests of every species (R1 round 2: the kit protocol alone cannot tell which species glues, because swapping
    two species' affinities leaves the kit cell's total unchanged when both are in it with equal units)."""
    p = protocols_of(rec)
    return p + ("glue",) if "bond" in p else p


def identifiability_d(world, n_alt_species: int = 3, proto: tuple | None = None) -> dict:
    cfg, p, s0, rec = world.cfg, world.params, world.state0, world.record
    proto = identification_protocols(rec) if proto is None else tuple(proto)
    slot, truth = None, None
    for j in range(cfg.n_agents):
        h, res = _obs_stream(cfg, p, s0, rec, j, proto)
        if res["confirmed"]:
            slot, truth = j, h
            break
    if slot is None:
        return {"protocol": list(proto), "evaluated": False, "reason": "protocol does not reveal the mechanism"}
    rows = []
    for alt in alternatives_d(world, n_alt_species):
        h, _ = _obs_stream(cfg, alt["params"], s0, rec, slot, proto)
        rows.append({"name": alt["name"], "kind": alt["kind"], "delta": alt.get("delta"), "distinguished": h != truth})
    th = [r for r in rows if r["kind"] == "threshold"]
    und = [abs(r["delta"]) for r in th if not r["distinguished"]]
    return {"protocol": list(proto), "evaluated": True, "slot": slot, "n_alternatives": len(rows),
            "roles_identified": all(r["distinguished"] for r in rows if r["kind"] == "role"),
            "all_distinguished": all(r["distinguished"] for r in rows),
            "threshold_max_undistinguished_delta": (max(und) if und else 0) if th else None, "alternatives": rows}


# ------------------------------------------------------------------------------------------------ per-world checks
def world_checks_d(world, identify: bool = True) -> dict:
    from . import controllers as CT
    from .family_d import functional_check
    from .functional import compact
    cfg, p, s0, rec = world.cfg, world.params, world.state0, world.record
    A = cfg.n_agents
    out = {"family": world.family, "seed_used": world.seed_used, "mtype": rec["mtype"]}
    poss = [CT.privileged(cfg, p, s0, rec, j, energy=cfg.agent_energy_cap, horizon=4 * cfg.horizon) for j in range(A)]
    reach = [CT.privileged(cfg, p, s0, rec, j) for j in range(A)]
    out["possible"] = any(r["success"] for r in poss)
    out["reachable"] = any(r["success"] for r in reach)
    ok = [r for r in reach if r["success"]]
    if ok:
        b = min(ok, key=lambda r: r["tick"])
        out["reach_best"] = {k: b[k] for k in ("slot", "tick", "actions", "energy_spent", "observed")}
    ctrl_ok = not any(CT.privileged(cfg, p, s0, rec, j, control=True)["any_trigger"] for j in range(A))
    na = []
    for name, plans in rec.get("controls", {}).items():
        if name == "construction_replaced_by_wait":
            continue
        plans = plans if (plans and isinstance(plans[0][0], list)) else [plans]
        for pl in plans:
            na.append(not any(CT.privileged(cfg, p, s0, dict(rec, plan=pl), j)["any_trigger"] for j in range(A)))
    out["control_clean"] = ctrl_ok
    out["no_artifact_controls_clean"] = all(na)
    out["n_no_artifact_controls"] = len(na)
    if ok:
        fc = functional_check(cfg, p, s0, rec, out["reach_best"]["slot"])
        out["functional"] = fc.get("verdict") == "functional"
        out["functional_check"] = compact(fc) if "test" in fc else fc
        if "placed_reported" in fc:
            out["functional_check"]["placed_reported"] = fc["placed_reported"]
    else:
        out["functional"] = False
    proto = protocols_of(rec)
    relaxed = dict(energy=cfg.agent_energy_cap, horizon=4 * cfg.horizon)
    obs_inf = [CT.ObsExperimenter(cfg, p, s0, rec, j, protocols=proto, **relaxed).experiment() for j in range(A)]
    obs_life = [CT.ObsExperimenter(cfg, p, s0, rec, j, protocols=proto).experiment() for j in range(A)]
    out["observable"] = any(o["confirmed"] for o in obs_inf)
    out["observable_one_life"] = any(o["confirmed"] for o in obs_life)
    out["obs_false_positive"] = any(o["false_positive"] for o in obs_inf + obs_life)
    oi = [o for o in obs_inf if o["confirmed"]]
    if oi:
        out["obs_relaxed_ticks"] = min(o["ticks_run"] for o in oi)
    if identify:
        out["identifiability"] = identifiability_d(world)
    return out


# ------------------------------------------------------------------------------------------------ random events
def aux_d(world) -> dict:
    """Per-world aux arrays of the D events (a DiscWorld or its record)."""
    rec = world.record if hasattr(world, "record") else world
    r = rec["roles"]
    hp = rec["hidden_parameters"]
    if rec.get("artifact", {}).get("removal_test") == "placed":            # a fuel bed (D-hearth, E-ignheat, F-hearth)
        return {"B": np.int32(r["B"]), "X": np.int32(r["X"]), "cB": np.int32(hp["bed_units"]),
                "cX": np.int32(hp["process_units"])}
    return {"G": np.int32(r["G"]), "X": np.int32(r["X"]), "cX": np.int32(hp["reactant_units"]),
            "kb": np.int32(hp["bond_degree_needed"])}


def events_d(cfg, record):
    """jax events_fn for ``calibration.event_rollouts`` (per world, per tick; aux from ``aux_d``). The primary
    manifestation's observed flag comes from the family's jax detector (``detect.jax_detector``)."""
    import jax.numpy as jnp
    from .detect import jax_detector
    mtype = record["mtype"]
    det = jax_detector(cfg, record)
    r_proc = int(record["detector"]["reaction"])

    def pick(m, idx):                                   # m [B, ..., K], idx [B] -> m[..., idx]
        sh = (idx.shape[0],) + (1,) * (m.ndim - 1)
        return jnp.take_along_axis(m, idx.astype(jnp.int32).reshape(sh), axis=-1)[..., 0]

    def f(p, s0, s1, ev, x, mem):
        alive = s0["agent_alive"] > 0
        carry = s1["agent_carry"].astype(jnp.int64)
        m0 = s0["cell_matter"].astype(jnp.int64)
        m1 = s1["cell_matter"].astype(jnp.int64)
        rx = ev["rx_cell_count"]
        trig, seen, mem2, _ = det(p, s0, s1, ev, mem)
        out = {"processed": rx[:, r_proc] > 0, "processed_observed": seen}
        if mtype == "hearth":
            B, X, cB, cX = x["B"], x["X"], x["cB"].astype(jnp.int64), x["cX"].astype(jnp.int64)
            cb = pick(carry, B)
            out["grasp_fuel"] = jnp.any((cb >= 1) & alive, -1)
            out["carry_bed"] = jnp.any((cb >= 2 * cB[:, None]) & alive, -1)
            b1, x1 = pick(m1, B), pick(m1, X)
            b0, x0 = pick(m0, B), pick(m0, X)
            co = (b1 >= cB[:, None, None]) & (x1 >= cX[:, None, None])
            out["bed_built"] = jnp.any(co, axis=(1, 2))
            out["lit_any"] = rx[:, 0] > 0
            lit = (b0 >= cB[:, None, None]) & (x0 >= cX[:, None, None]) & (b1 < b0)
            out["bed_lit"] = (rx[:, 0] > 0) & jnp.any(lit, axis=(1, 2))
        else:
            from ...law import bond_degree
            G, X, cX, kb = x["G"], x["X"], x["cX"].astype(jnp.int64), x["kb"].astype(jnp.int64)
            out["grasp_glue"] = jnp.any((pick(carry, G) >= 1) & alive, -1)
            bond = s1["cell_bond"]
            deg = bond_degree(jnp, bond).astype(jnp.int64)
            out["bond_any"] = jnp.any(bond > 0, axis=(1, 2, 3))
            xs = pick(m1, X) >= cX[:, None, None]
            out["x_bonded"] = jnp.any(xs & (deg >= 1), axis=(1, 2))
            out["x_bonded_kb"] = jnp.any(xs & (deg >= kb[:, None, None]), axis=(1, 2))
        return out, mem2
    return f


def staged_snapshots_d(world, slot=None) -> tuple:
    """The privileged plan's states at the family D stages: start, kit (after the last GRASP), built (after the last
    RELEASE / ATTACH: the artifact exists), lit (hearth: after the bed is lit)."""
    from . import controllers as CT
    cfg, p, s0, rec = world.cfg, world.params, world.state0, world.record
    slot = int(rec["feasibility"]["best"]["slot"]) if slot is None else int(slot)
    run = CT.Run(cfg, p, s0, rec, slot)
    plan = [tuple(x) for x in rec["plan"]]
    snaps = {"start": {k: np.array(v, copy=True) for k, v in s0.items()}}
    kinds = [st[0] for st in plan]
    i_built = max(i for i, k in enumerate(kinds) if k in ("release", "attach"))
    if rec["mtype"] == "vessel":
        i_built = max(i for i, k in enumerate(kinds) if k == "release")     # glue placed, not yet bonded
    for i, st in enumerate(plan):
        CT.run_plan(run, [st])
        snap = {k: np.array(v, copy=True) for k, v in run.s.items()}
        if st[0] == "grasp" and (i + 1 >= len(kinds) or kinds[i + 1] != "grasp"):
            snaps["kit"] = snap
        if i == i_built:
            snaps["built"] = snap
        if st[0] == "ignite":
            snaps["lit"] = snap
    return snaps, slot, run.first is not None


def summarise(ro, names) -> dict:
    return CAL.summarise_events(ro, names)


def calibrate_def(family: str, n_worlds: int = 32, split: str = "train", total_transitions: float = 2e7,
                  staged_transitions: float = 2e6, n_slots: int = 1024, seed: int = 0, workers: int = 1,
                  identify: bool = True, checks: int | None = None, log=None) -> dict:
    """Family D calibration record (development data only)."""
    from ...env.pool import WorldPool
    from .. import disc
    t0, w0 = time.process_time(), time.time()
    pool, records = disc.build_pool(family, n_worlds, split, workers=workers)
    worlds = [disc.generate(family, s, split) for s in pool.seeds]
    if log:
        log(f"{family}: pool of {len(pool)} built in {time.time() - w0:.0f}s")
    cw = worlds[: (checks if checks is not None else len(worlds))]
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers) as px:
            rows = px.starmap(world_checks_d, [(w, identify) for w in cw], chunksize=1)
    else:
        rows = [world_checks_d(w, identify) for w in cw]
    n = len(rows)
    if log:
        log(f"{family}: per-world checks done ({time.time() - w0:.0f}s)")

    def frac(key):
        k = sum(1 for r in rows if r.get(key))
        return {"k": k, "n": n, "p": k / n if n else None, "ci95": list(CAL.clopper_pearson(k, n)) if n else None}
    ident = [r["identifiability"] for r in rows if identify and r.get("identifiability", {}).get("evaluated")]
    mtype = records[0]["mtype"]
    names = EVENTS_D[mtype] + ("processed_observed",)
    cfg = pool.cfg
    aux = CAL.stack_aux([aux_d(w) for w in worlds])
    direct = {}
    for i, pol in enumerate(("uniform", "random_survival")):
        ro = CAL.event_rollouts(cfg, pool, events_d(cfg, records[0]), pol, total_transitions, n_slots, seed + i,
                                aux=aux)
        direct[pol] = summarise(ro, names)
        direct[pol]["wall_seconds"] = ro["wall_seconds"]
        direct[pol]["discoverability"] = CAL.discoverability_table(ro["L"], ro["first"]["processed"], seed=seed + i)
        direct[pol]["discoverability_observed"] = CAL.discoverability_table(ro["L"], ro["first"]["processed_observed"],
                                                                           seed=seed + 7 + i)
        if log:
            log(f"{family} {pol}: " + ", ".join(f"{k} {direct[pol][k]['q']:.2e}" for k in names))
    good = []
    for w in worlds:
        sn, sl, ok = staged_snapshots_d(w)
        if ok:
            good.append((w, sn))
    conditional = {}
    for st in STAGES_D[mtype][1:]:
        sub = WorldPool(cfg, [w.seed_requested for (w, _) in good], [w.params for (w, _) in good],
                        [sn[st] for (_, sn) in good], [{} for _ in good])
        ax = CAL.stack_aux([aux_d(w) for (w, _) in good])
        conditional[st] = {}
        for i, pol in enumerate(("uniform", "random_survival")):
            ro = CAL.event_rollouts(cfg, sub, events_d(cfg, records[0]), pol, staged_transitions, n_slots,
                                    seed + 10 + i, aux=ax)
            conditional[st][pol] = summarise(ro, names)
        if log:
            log(f"{family} from {st}: " + ", ".join(f"{k} {conditional[st]['uniform'][k]['q']:.3f}" for k in names))
    chain = {}
    for pol in ("uniform", "random_survival"):
        ce = CAL.chain_estimate(direct, conditional, pol, CHAIN_D[mtype])
        Lbar = direct[pol]["mean_transitions_per_episode"]
        pq = ce["p_success_per_episode"]
        ce["label"] = "OPTIMISTIC chained estimate (staged states from the privileged plan); never an observed rate"
        ce["expected_transitions_to_first_success"] = (Lbar / pq) if pq > 0 else None
        lo, hi = ce["ci95_conservative"]
        ce["expected_transitions_ci95"] = [(Lbar / hi) if hi > 0 else None, (Lbar / lo) if lo > 0 else None]
        obs = direct[pol]["processed"]
        ce["observed_direct_q"] = obs
        ce["best_estimate"] = ({"source": "observed (direct)", "q": obs["q"],
                                "transitions_to_first": (Lbar / obs["q"]) if obs["q"] > 0 else None}
                               if obs["episodes"] > 0 else
                               {"source": "chained (optimistic: an UPPER estimate of q)", "q": pq,
                                "transitions_to_first": ce["expected_transitions_to_first_success"],
                                "observed_q_upper_95": obs["ci95"][1]})
        chain[pol] = ce
    acts = [r["reach_best"]["actions"] for r in rows if "reach_best" in r]
    return {"schema": DEF_SCHEMA, "note": CAL.LABEL_NOTE, "data": "DEVELOPMENT DATA ONLY", "family": family,
            "mtype": mtype, "split": split, "n_worlds": len(pool),
            "seeds_sha256": hashlib.sha256(json.dumps(pool.seeds).encode()).hexdigest(),
            "records_sha256": hashlib.sha256(json.dumps([r["params_sha256"] for r in records]).encode()).hexdigest(),
            "generation": {"tries_median": float(np.median([w.summary["tries"] for w in worlds])),
                           "rejections": _merge([w.summary["rejections"] for w in worlds])},
            "checks": {"n_worlds_checked": n, "possible": frac("possible"), "reachable": frac("reachable"),
                       "control_clean": frac("control_clean"),
                       "no_artifact_controls_clean": frac("no_artifact_controls_clean"),
                       "functional": frac("functional"),
                       "observable": frac("observable"), "observable_one_life": frac("observable_one_life"),
                       "obs_false_positive": frac("obs_false_positive"),
                       "identifiable_roles": {"k": sum(1 for i in ident if i["roles_identified"]), "n": len(ident)},
                       "identifiable_all": {"k": sum(1 for i in ident if i["all_distinguished"]), "n": len(ident)},
                       "threshold_max_undistinguished_delta": sorted({i["threshold_max_undistinguished_delta"]
                                                                       for i in ident if i.get(
                                                                           "threshold_max_undistinguished_delta")
                                                                       is not None}),
                       "functional_test_delta_median": _median([r["functional_check"].get("test_delta")
                                                                 for r in rows if r.get("functional")]),
                       "functional_placebo_max_max": max([r["functional_check"].get("placebo_max") or 0
                                                          for r in rows if r.get("functional")], default=None),
                       "reach_actions_median": _median(acts),
                       "reach_actions_range": [int(min(acts)), int(max(acts))] if acts else None,
                       "reach_energy_median": _median([r["reach_best"]["energy_spent"] for r in rows
                                                       if "reach_best" in r]),
                       "per_world": rows},
            "direct": direct, "conditional": conditional, "chain": chain, "staged_worlds": len(good),
            "cpu_seconds_main": time.process_time() - t0, "wall_seconds": time.time() - w0,
            "_records": records}


def _median(v):
    v = [x for x in v if x is not None]
    return float(np.median(v)) if v else None


def _merge(dicts) -> dict:
    out: dict = {}
    for d in dicts:
        for k, v in d.items():
            out[k] = out.get(k, 0) + int(v)
    return out


# ================================================================================================ families E and F
BLIND = ("react", "heat", "mix", "mixheat")


def informed_protocols(rec) -> tuple:
    """The protocol a reference experimenter would use if it ALREADY KNEW the component mechanism types (the
    analogue of prior learning on the component worlds): only the components' protocols, in order."""
    m = rec["mtype"]
    if m in ("catmix", "heatmix"):
        return ("mix",) if m == "catmix" else ("heat", "mix")
    if m == "ignheat":
        return ("bed",)
    if m == "chain3":
        return tuple(dict.fromkeys({"thermal": "heat", "catalysis": "mix", "mixing": "mix"}[t]
                                   for t in rec["step_types"]))
    if m == "hearth":
        return ("bed", "mix")
    if m == "vessel":
        return ("bond", "mix")
    return BLIND


def blind_protocols(rec) -> tuple:
    m = rec["mtype"]
    if m in ("ignheat", "hearth"):
        return BLIND + ("bed",)
    if m == "vessel":
        return BLIND + ("bond",)
    return BLIND


def _obs(cfg, p, s0, rec, j, proto, relaxed=True):
    from . import controllers as CT
    kw = dict(energy=cfg.agent_energy_cap, horizon=4 * cfg.horizon) if relaxed else {}
    return CT.ObsExperimenter(cfg, p, s0, rec, j, protocols=proto, stop_on_first=False, **kw).experiment()


def _first_confirmed_tick(res) -> int | None:
    prim = res.get("claims") or []
    ticks = [c["tick"] for c in prim if "cell_firing" in c.get("manifestations", [])]
    return min(ticks) if ticks else None


def world_checks_ef(world, variants: dict | None = None) -> dict:
    """Per-world checks of an E composite (with its matched variants) or an F world."""
    from . import controllers as CT
    from .chains import trace_opportunities
    cfg, p, s0, rec = world.cfg, world.params, world.state0, world.record
    A = cfg.n_agents
    out = {"family": world.family, "seed_used": world.seed_used, "mtype": rec["mtype"]}
    poss = [CT.privileged(cfg, p, s0, rec, j, energy=cfg.agent_energy_cap, horizon=4 * cfg.horizon) for j in range(A)]
    reach = [CT.privileged(cfg, p, s0, rec, j) for j in range(A)]
    out["possible"] = any(r["success"] for r in poss)
    out["reachable"] = any(r["success"] for r in reach)
    ok = [r for r in reach if r["success"]]
    if ok:
        b = min(ok, key=lambda r: r["tick"])
        out["reach_best"] = {k: b[k] for k in ("slot", "tick", "actions", "energy_spent", "observed")}
    out["control_clean"] = not any(CT.privileged(cfg, p, s0, rec, j, control=True)["any_trigger"] for j in range(A))
    sk = rec.get("controls", {}).get("skip_step", [])
    out["step_skipping_controls_clean"] = all(not CT.privileged(cfg, p, s0, dict(rec, plan=pl), j)["any_trigger"]
                                              for pl in sk for j in range(A))
    out["n_step_skipping_controls"] = len(sk)
    if rec.get("artifact") and ok:
        from .family_d import functional_check
        from .functional import compact
        fc = functional_check(cfg, p, s0, rec, out["reach_best"]["slot"])
        out["functional"] = fc.get("verdict") == "functional"
        out["functional_check"] = compact(fc) if "test" in fc else fc
    # the privileged run's opportunity trace (feasibility reference): accessible nodes at the start and the end
    if ok and rec.get("opportunity_graph"):
        run = CT.Run(cfg, p, s0, rec, out["reach_best"]["slot"])
        states, events = [run.s], []
        orig = run.step

        def step(a):
            d = orig(a)
            states.append(run.s)
            events.append(run.last[2])
            return d
        run.step = step
        CT.run_plan(run, [tuple(x) for x in rec["plan"]])
        tr = trace_opportunities(cfg, p, rec, states, events)
        out["opportunity_trace_privileged"] = {k: tr[k] for k in ("accessible_at_start", "accessible_at_end",
                                                                  "ever_accessible", "opened", "manifested",
                                                                  "order_respects_edges")} | {
            "nodes": {n: {k: v for k, v in d.items()} for n, d in tr["nodes"].items()}}
    blind = [_obs(cfg, p, s0, rec, j, blind_protocols(rec)) for j in range(A)]
    inf = [_obs(cfg, p, s0, rec, j, informed_protocols(rec)) for j in range(A)]
    life = [_obs(cfg, p, s0, rec, j, informed_protocols(rec), relaxed=False) for j in range(A)]
    out["observable_type_blind"] = any(o["confirmed"] for o in blind)
    out["observable_informed"] = any(o["confirmed"] for o in inf)
    out["observable_informed_one_life"] = any(o["confirmed"] for o in life)
    out["obs_false_positive"] = any(o["false_positive"] for o in blind + inf + life)
    out["observable_any_law_informed"] = any(o["confirmed_any"] for o in inf)
    tb = [t for t in (_first_confirmed_tick(o) for o in blind) if t is not None]
    ti = [t for t in (_first_confirmed_tick(o) for o in inf) if t is not None]
    out["reference_ticks_to_outcome"] = {"type_blind": min(tb) if tb else None, "informed": min(ti) if ti else None,
                                         "label": "observation-only-reference (relaxed resources)"}
    for v, vw in (variants or {}).items():
        vr = vw.record
        if v == "a1":
            out["a1_closed"] = not any(CT.privileged(vw.cfg, vw.params, vw.state0, vr, j)["any_trigger"]
                                       for j in range(A))
            continue
        out[f"{v}_reachable"] = any(CT.privileged(vw.cfg, vw.params, vw.state0, vr, j)["success"] for j in range(A))
        prot = {"catalysis": ("mix",), "mixing": ("mix",), "thermal": ("heat",)}.get(
            (vr.get("steps") or [{}])[0].get("type"), ("heat",) if vr["mtype"] == "ignheat" and v == "c2" else BLIND)
        obs = [_obs(vw.cfg, vw.params, vw.state0, vr, j, prot) for j in range(A)]
        out[f"{v}_observable"] = any(o["confirmed"] for o in obs)
    return out


def events_ef(cfg, record):
    """Per-law manifestation events (cell or agent REACT), cell-only events, the primary's observed flag and, for
    worlds with an invention node, its creation predicate (hearth: bed built / bed lit; vessel: X in a cell with
    bond degree >= 1 / >= k_b)."""
    import jax.numpy as jnp
    from .detect import jax_detector
    det = jax_detector(cfg, record)
    R = int(record.get("n_reactions", len(record["laws"])))
    inv = None
    if record.get("artifact"):
        inv = events_d(cfg, dict(record, mtype="hearth" if record["artifact"]["removal_test"] == "placed"
                                 else "vessel"))

    def f(p, s0, s1, ev, x, mem):
        out = {}
        for r in range(R):
            out[f"law{r}_cell"] = ev["rx_cell_count"][:, r] > 0
            out[f"law{r}"] = out[f"law{r}_cell"] | (ev["rx_agent_count"][:, r] > 0)
        trig, seen, mem2, _ = det(p, s0, s1, ev, mem)
        out["primary"], out["primary_observed"] = trig, seen
        if inv is not None:
            e2, _ = inv(p, s0, s1, ev, x, mem)
            for k in ("bed_built", "bed_lit", "x_bonded", "x_bonded_kb"):
                if k in e2:
                    out[k] = e2[k]
        return out, mem2
    return f


def calibrate_family_ef(family: str, n_worlds: int = 24, split: str = "train", total_transitions: float = 4e6,
                        staged_transitions: float = 1e6, n_slots: int = 1024, seed: int = 0, workers: int = 1,
                        identify: bool = False, checks: int | None = None, log=None) -> dict:
    """Family E (composite + matched variants) or F calibration record (development data only). E: per-world checks
    on the composite with its variants, and random-policy rates in every variant pool (composite, c1, c2, a1). F:
    per-world checks, random per-node rates from state0 and the optimistic staged chain."""
    from ...env.pool import WorldPool
    from .. import disc
    t0, w0 = time.process_time(), time.time()
    letter = family.split("-", 1)[0]
    pool, records = disc.build_pool(family, n_worlds, split, workers=workers)
    worlds = [disc.generate(family, s, split) for s in pool.seeds]
    vpools = {}
    if letter == "E":
        for v in ("c1", "c2", "a1"):
            vpools[v] = disc.build_pool(f"{family}/{v}", n_worlds, split, workers=workers)
            assert [x["seed_used"] for x in vpools[v][0].summaries] == [x["seed_used"] for x in pool.summaries]
    if log:
        log(f"{family}: pools built in {time.time() - w0:.0f}s")
    cw = list(range(checks if checks is not None else len(worlds)))
    jobs = []
    for i in cw:
        vs = {v: disc.generate(f"{family}/{v}", pool.seeds[i], split) for v in vpools} if letter == "E" else {}
        jobs.append((worlds[i], vs))
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers) as px:
            rows = px.starmap(world_checks_ef, jobs, chunksize=1)
    else:
        rows = [world_checks_ef(*j) for j in jobs]
    n = len(rows)
    if log:
        log(f"{family}: per-world checks done ({time.time() - w0:.0f}s)")

    def frac(key):
        vals = [r[key] for r in rows if key in r]
        k = sum(1 for v in vals if v)
        m = len(vals)
        return {"k": k, "n": m, "p": k / m if m else None, "ci95": list(CAL.clopper_pearson(k, m)) if m else None}
    keys = ["possible", "reachable", "control_clean", "step_skipping_controls_clean", "functional",
            "observable_type_blind", "observable_informed", "observable_informed_one_life", "obs_false_positive",
            "c1_reachable", "c1_observable", "c2_reachable", "c2_observable", "a1_closed"]
    checks_out = {k: frac(k) for k in keys if any(k in r for r in rows)}
    tb = [r["reference_ticks_to_outcome"]["type_blind"] for r in rows if r["reference_ticks_to_outcome"]["type_blind"]]
    ti = [r["reference_ticks_to_outcome"]["informed"] for r in rows if r["reference_ticks_to_outcome"]["informed"]]
    checks_out["reference_ticks_to_outcome_median"] = {"type_blind": _median(tb), "informed": _median(ti),
                                                       "label": "observation-only-reference; informed = told the "
                                                                "component mechanism types (prior-knowledge analogue)"}
    acc = [r["opportunity_trace_privileged"] for r in rows if "opportunity_trace_privileged" in r]
    if acc:
        checks_out["opportunity_expansion_privileged"] = {
            "accessible_at_start_median": _median([a["accessible_at_start"] for a in acc]),
            "accessible_at_end_median": _median([a["accessible_at_end"] for a in acc]),
            "ever_accessible_median": _median([a["ever_accessible"] for a in acc]),
            "opened_median": _median([a["opened"] for a in acc]),
            "order_respects_edges": sum(1 for a in acc if a["order_respects_edges"]), "n": len(acc)}
    checks_out["per_world"] = rows
    cfg = pool.cfg
    rec0 = records[0]
    aux = CAL.stack_aux([aux_d(w) for w in worlds]) if rec0.get("artifact") else None
    names = None
    direct = {}
    pools_all = {"composite": (pool, records, aux)}
    for v, (vp, vr) in vpools.items():               # variant records keep the composite's roles (aux) when it
        pools_all[v] = (vp, vr, CAL.stack_aux([aux_d(r) for r in vr]) if vr[0].get("artifact") else None)
    for vname, (vp, vr, vaux) in pools_all.items():
        direct[vname] = {}
        for i, pol in enumerate(("uniform", "random_survival")):
            ro = CAL.event_rollouts(vp.cfg, vp, events_ef(vp.cfg, vr[0]), pol, total_transitions, n_slots,
                                    seed + i, aux=vaux)
            names = sorted(ro["first"])
            dd = summarise(ro, names)
            dd["wall_seconds"] = ro["wall_seconds"]
            dd["discoverability"] = CAL.discoverability_table(ro["L"], ro["first"]["primary"], seed=seed + i)
            direct[vname][pol] = dd
            if log:
                log(f"{family} [{vname}] {pol}: " + ", ".join(f"{k} {dd[k]['q']:.2e}" for k in names))
    # optimistic staged chain on the composite / F world: P(law0 | start) x P(primary | after each earlier law)
    good, stages = [], []
    for w in worlds:
        sn, ok = _staged_ef(w)
        if ok:
            good.append((w, sn))
    if good:
        stages = [k for k in good[0][1] if k != "start" and all(k in sn for _, sn in good)]
    conditional = {}
    for st in stages:
        sub = WorldPool(cfg, [w.seed_requested for (w, _) in good], [w.params for (w, _) in good],
                        [sn[st] for (_, sn) in good], [{} for _ in good])
        ax = CAL.stack_aux([aux_d(w) for (w, _) in good]) if rec0.get("artifact") else None
        conditional[st] = {}
        for i, pol in enumerate(("uniform", "random_survival")):
            ro = CAL.event_rollouts(cfg, sub, events_ef(cfg, rec0), pol, staged_transitions, n_slots, seed + 10 + i,
                                    aux=ax)
            conditional[st][pol] = summarise(ro, sorted(ro["first"]))
        if log:
            log(f"{family} from {st}: primary {conditional[st]['uniform']['primary']['q']:.3f}")
    chain = {}
    if stages:
        factors = [(_first_event(stages[0], rec0), "start")] + [(_next_event(stages, i, rec0), st)
                                                                for i, st in enumerate(stages)]
        for pol in ("uniform", "random_survival"):
            ce = CAL.chain_estimate({pol: direct["composite"][pol]}, conditional, pol, factors)
            Lbar = direct["composite"][pol]["mean_transitions_per_episode"]
            pq = ce["p_success_per_episode"]
            ce["label"] = "OPTIMISTIC chained estimate (staged states from the privileged plan); never an observed rate"
            ce["expected_transitions_to_first_success"] = (Lbar / pq) if pq > 0 else None
            obs = direct["composite"][pol]["primary"]
            ce["best_estimate"] = ({"source": "observed (direct)", "q": obs["q"],
                                    "transitions_to_first": (Lbar / obs["q"]) if obs["q"] > 0 else None}
                                   if obs["episodes"] > 0 else
                                   {"source": "chained (optimistic: an UPPER estimate of q)", "q": pq,
                                    "transitions_to_first": ce["expected_transitions_to_first_success"],
                                    "observed_q_upper_95": obs["ci95"][1]})
            chain[pol] = ce
    return {"schema": DEF_SCHEMA, "note": CAL.LABEL_NOTE, "data": "DEVELOPMENT DATA ONLY", "family": family,
            "mtype": rec0["mtype"], "split": split, "n_worlds": len(pool),
            "seeds_sha256": hashlib.sha256(json.dumps(pool.seeds).encode()).hexdigest(),
            "records_sha256": hashlib.sha256(json.dumps([r["params_sha256"] for r in records]).encode()).hexdigest(),
            "variant_records_sha256": {v: hashlib.sha256(json.dumps([r["params_sha256"] for r in vr]).encode()
                                                         ).hexdigest() for v, (_, vr) in vpools.items()},
            "generation": {"tries_median": float(np.median([w.summary["tries"] for w in worlds])),
                           "rejections": _merge([w.summary["rejections"] for w in worlds])},
            "checks": checks_out, "direct": direct, "conditional": conditional, "chain": chain,
            "staged_worlds": len(good), "cpu_seconds_main": time.process_time() - t0,
            "wall_seconds": time.time() - w0, "_records": records}


def _first_event(stage: str, rec) -> str:
    """The event that leads into a stage (the first factor of the chain)."""
    if stage == "built":
        return "bed_built" if rec.get("artifact", {}).get("removal_test") == "placed" else "x_bonded_kb"
    if stage.startswith("after_law"):
        return "law" + stage[len("after_law"):]
    return "law0"


def _next_event(stages, i, rec) -> str:
    return _first_event(stages[i + 1], rec) if i + 1 < len(stages) else "primary"


def _staged_ef(world) -> tuple:
    """States of the privileged plan after each earlier law first manifested (after_law0, after_law1, ...; for
    invention worlds: built = the artifact constructed, lit / bonded = its function started)."""
    from . import controllers as CT
    cfg, p, s0, rec = world.cfg, world.params, world.state0, world.record
    slot = int(rec["feasibility"]["best"]["slot"])
    run = CT.Run(cfg, p, s0, rec, slot)
    snaps = {"start": {k: np.array(v, copy=True) for k, v in s0.items()}}
    R = int(rec.get("n_reactions", len(rec["laws"])))
    final = int(rec["detector"]["reaction"])
    orig = run.step
    cs = rec.get("artifact", {}).get("checkpoint_stage")
    seen = set()

    def step(a):
        d = orig(a)
        ev = run.last[2]
        for r in range(R):
            if r != final and r not in seen and (int(np.asarray(ev["rx_cell_count"])[r]) > 0):
                seen.add(r)
                if not rec.get("artifact") or r != 0:
                    snaps[f"after_law{r}"] = {k: np.array(v, copy=True) for k, v in run.s.items()}
        return d
    run.step = step
    plan = [tuple(x) for x in rec["plan"]]
    for i, st in enumerate(plan):
        CT.run_plan(run, [st])
        if cs is not None and i == int(cs):
            snaps["built"] = {k: np.array(v, copy=True) for k, v in run.s.items()}
    order = ["start"] + (["built"] if "built" in snaps else []) + sorted(k for k in snaps if k.startswith("after_law"))
    return {k: snaps[k] for k in order}, run.first is not None


# ================================================================================================ family A v2
def events_a2(cfg, record):
    """A v2 thermal / ignition staged events: ``faces_x`` (an alive agent's front cell holds at least the law's units of
    X: the precondition of deliberate heating) and ``trigger`` (the law fires in a cell; the family's jax detector)."""
    import jax.numpy as jnp
    from ... import schema
    from .detect import jax_detector
    det = jax_detector(cfg, record)
    H, W = cfg.height, cfg.width
    D = jnp.asarray(schema.DIRS)

    def f(p, s0, s1, ev, x, mem):
        trig, seen, mem2, _ = det(p, s0, s1, ev, mem)
        pos = s1["agent_pos"].astype(jnp.int32)
        dd = D[s1["agent_dir"].astype(jnp.int32)]
        fy, fx = pos[..., 0] + dd[..., 0], pos[..., 1] + dd[..., 1]
        inb = (fy >= 0) & (fy < H) & (fx >= 0) & (fx < W)
        m = s1["cell_matter"].astype(jnp.int64)
        Xm = jnp.take_along_axis(m, x["X"].astype(jnp.int32).reshape(-1, 1, 1, 1), axis=-1)[..., 0]   # [B, H, W]
        b = jnp.arange(m.shape[0])[:, None]
        held = Xm[b, jnp.clip(fy, 0, H - 1), jnp.clip(fx, 0, W - 1)]
        faces = jnp.any(inb & (held >= x["cX"].astype(jnp.int64)[:, None]) & (s1["agent_alive"] > 0), -1)
        return {"faces_x": faces, "trigger": trig, "trigger_observed": seen}, mem2
    return f


def staged_a2(family: str, n_worlds: int = 32, split: str = "train", total_transitions: float = 2e7,
              staged_transitions: float = 2e6, n_slots: int = 1024, seed: int = 0, log=None) -> dict:
    """Observed (from state0) and OPTIMISTIC staged estimates for A v2 thermal / ignition: P(faces_x | start) x
    P(trigger | the privileged plan's state after it faced the deposit)."""
    from ...env.pool import WorldPool
    from .. import disc
    from . import controllers as CT
    pool, records = disc.build_pool(family, n_worlds, split)
    worlds = [disc.generate(family, s, split) for s in pool.seeds]
    cfg = pool.cfg
    aux = CAL.stack_aux([{"X": np.int32(w.record["roles"]["X"]), "cX": np.int32(w.record["hidden_parameters"]["reactant_units"])}
                         for w in worlds])
    names = ("faces_x", "trigger", "trigger_observed")
    direct, staged = {}, {}
    snaps = []
    for w in worlds:
        run = CT.Run(cfg, w.params, w.state0, w.record, int(w.record["feasibility"]["best"]["slot"]))
        CT.run_plan(run, [tuple(w.record["plan"][0])])                 # ("face", X)
        snaps.append({k: np.array(v, copy=True) for k, v in run.s.items()})
    sub = WorldPool(cfg, [w.seed_requested for w in worlds], [w.params for w in worlds], snaps, [{} for _ in worlds])
    for i, pol in enumerate(("uniform", "random_survival")):
        ro = CAL.event_rollouts(cfg, pool, events_a2(cfg, records[0]), pol, total_transitions, n_slots, seed + i, aux=aux)
        direct[pol] = CAL.summarise_events(ro, names)
        ro2 = CAL.event_rollouts(cfg, sub, events_a2(cfg, records[0]), pol, staged_transitions, n_slots, seed + 10 + i,
                                 aux=aux)
        staged[pol] = CAL.summarise_events(ro2, names)
        if log:
            log(f"{family} {pol}: direct trigger {direct[pol]['trigger']['q']:.3e}, faces_x {direct[pol]['faces_x']['q']:.3f};"
                f" from faced: trigger {staged[pol]['trigger']['q']:.3f}")
    chain = {}
    for pol in ("uniform", "random_survival"):
        ce = CAL.chain_estimate({pol: direct[pol]}, {"faced": staged}, pol, [("faces_x", "start"), ("trigger", "faced")])
        ce["label"] = "OPTIMISTIC chained estimate (the privileged agent's staged state after facing the deposit)"
        ce["observed_direct_q"] = direct[pol]["trigger"]
        chain[pol] = ce
    return {"direct_events": direct, "staged_from_faced": staged, "chain": chain}

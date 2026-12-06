"""E7/v3 runner (crucible6/evidence/PROCEDURES.md section E7/v3; post-result change D6-32, defect C6-E7-1).

Identical to E7/v2 (``proc_e7``: units, controllers, designed units, C1-C6, C8, C9 with every threshold and the
D6-27 amendments) except:
* fresh seeds (generated 8,900,000 + 10,000 * config_index + i; E7-T 8,950,000 + i; pilots 9,900,000+);
* C7: during the run every (unit, tick) (and every D3 variant) is tested for each fault kind's applicability; for
  each kind, k = 3 applicable events are drawn without replacement, uniformly, by a partial Fisher-Yates shuffle driven
  by rng.hash4(0x7E7, kind index, STREAM_LEARNER, draw); the fault is injected at each drawn event (state rebuilt by
  replaying the unit's recorded trajectory on the reference backend) and must be reported at that tick. A kind with
  fewer than k applicable events fails C7 (coverage), never a silent skip.
"""
from __future__ import annotations

import os
from collections import defaultdict

import numpy as np

from .. import rng
from . import proc_e7 as V2
from .comm import e7oracle as O
from .common import Context, criterion, load_world
from .proc_e7 import FAULT_KINDS, check_prerequisites, detect_backends  # noqa: F401  (accept's refusal hook)

VERSION = "E7/v3"
SEED_BASE = {"E7-A": 8_900_000, "E7-B": 8_910_000, "E7-C": 8_920_000, "E7-T": 8_950_000}
PILOT_SEED_BASE = {"E7-A": 9_900_000, "E7-B": 9_910_000, "E7-C": 9_920_000, "E7-T": 9_950_000}
PLANS = {"full": {"worlds": 10, "ticks": 300, "variants": 8},
         "pilot": {"worlds": 2, "ticks": 300, "variants": 8},        # full tick length (late-window effects)
         "quick": {"worlds": 1, "ticks": 25, "variants": 2}}
K_PER_KIND = {"full": 3, "pilot": 3, "quick": 1}
SELECT_SEED = 0x7E7


# ---------------------------------------------------------------------------------------------- event selection
def choose_events(n_events: int, k: int, kind_index: int) -> list[int]:
    """k distinct indices of [0, n_events) (all of them if fewer), uniformly, by a partial Fisher-Yates shuffle
    driven by rng.hash4(0x7E7, kind_index, STREAM_LEARNER, draw)."""
    pool = list(range(int(n_events)))
    m = min(int(k), len(pool))
    for d in range(m):
        h = int(rng.hash4(np, np.uint32(SELECT_SEED), np.int64(kind_index), rng.STREAM_LEARNER, np.uint32(d)))
        j = d + h % (len(pool) - d)
        pool[d], pool[j] = pool[j], pool[d]
    return pool[:m]


def applicable_events(units: list, designed: list) -> dict:
    """kind -> ordered list of events: (unit index, tick, speaker) for generated / E7-T units in run order, then
    ("D3", variant) events for the mark kind."""
    ev = {k: [] for k in FAULT_KINDS}
    for ui, u in enumerate(units):
        for kind, rows in (u.get("applicable") or {}).items():
            ev[kind] += [(ui, int(t), int(sp)) for t, sp in rows]
    for d in designed:
        if d.get("unit") == "D3" and d.get("replay") and d["replay"].get("hash_equal") and \
                d["replay"].get("perceives_after_restore"):
            ev["mark_erased_after_restore"].append(("D3", int(d["variant"]), -1))
    return ev


# ---------------------------------------------------------------------------------------------- fault functions
def _inbox_fault(B, cfg, params, s1, ev, mutate) -> bool | None:
    ib = np.array(B.inbox(cfg, params, s1), copy=True)
    r, blocked = O.reach(cfg, params, s1)
    sp = O.speaking(cfg, s1)
    alive = np.asarray(s1["agent_alive"]) == 1
    pos = np.asarray(s1["agent_pos"]).astype(int)
    got = mutate(cfg, ib, r, blocked, sp, alive, pos, O.frames(cfg, s1))
    if got is None:
        return None
    return O.check_delivery(cfg, params, s1, ev, impl_inbox=got).get("inbox_mismatch_pairs", 0) > 0


def _alter(cfg, ib, r, blocked, sp, alive, pos, fr):
    pairs = np.argwhere(r & sp[:, None])
    if not len(pairs):
        return None
    i, j = pairs[0]
    ib[j, i, 0] = 1 + (int(ib[j, i, 0]) % cfg.n_symbols)
    return ib


def _out_of_range(cfg, ib, r, blocked, sp, alive, pos, fr):
    if cfg.m3.comm_range < 0:
        return None
    for i in np.flatnonzero(sp):
        for j in np.flatnonzero(alive):
            if i != j and int(np.abs(pos[i] - pos[j]).max()) > cfg.m3.comm_range:
                ib[j, i] = fr[i]
                return ib
    return None


def _los(cfg, ib, r, blocked, sp, alive, pos, fr):
    pairs = np.argwhere(blocked & sp[:, None])
    if not len(pairs):
        return None
    i, j = pairs[0]
    ib[j, i] = fr[i]
    return ib


def inject(kind: str, B, cfg, params, s0, s, a, u, s1, ev, turns, speaker: int) -> bool | None:
    """Inject ``kind`` at this transition; True = reported by the corresponding check, None = not applicable."""
    if kind == "symbol_altered":
        return _inbox_fault(B, cfg, params, s1, ev, _alter)
    if kind == "out_of_range_shown":
        return _inbox_fault(B, cfg, params, s1, ev, _out_of_range)
    if kind == "los_blocked_delivered":
        return _inbox_fault(B, cfg, params, s1, ev, _los)
    if kind == "heard_count_off_by_one":
        ev2 = dict(ev, heard_count=np.asarray(ev["heard_count"]) + np.eye(cfg.n_agents, dtype=np.int32)[0])
        return O.check_delivery(cfg, params, s1, ev2, impl_inbox=B.inbox(cfg, params, s1))["heard_count_mismatch"] > 0
    if kind == "transfer_creates_energy":
        ok = [r for r in turns if r["ok"] and r["kind"] == "E"]
        if not ok:
            return None
        bad = dict(s1, agent_energy=np.array(s1["agent_energy"], copy=True))
        bad["agent_energy"][ok[0]["pre"]["target"]] += 1
        return V2.check_transfer_tick(cfg, params, s0, s, bad, ev, turns)["identity_violation"] > 0
    if kind == "recv_off_by_one":
        ok = [r for r in turns if r["ok"]]
        if not ok:
            return None
        bad = dict(s1, agent_recv_units=np.array(s1["agent_recv_units"], copy=True))
        bad["agent_recv_units"][ok[0]["pre"]["target"]] += 1
        return V2.check_transfer_tick(cfg, params, s0, s, bad, ev, turns)["recv_mismatch"] > 0
    i = int(speaker)
    if i < 0 or not np.asarray(u)[i].any():
        return None
    c = int((np.asarray(u)[i] > 0).sum()) * int(cfg.m3.utter_cost)
    if kind == "utterance_charged_twice":
        def fake(cfg_, p_, s_, a_, u_):
            o, e = B.step_envfree(cfg_, p_, s_, a_, u_)
            if np.asarray(u_)[i].any():
                o = dict(o, agent_energy=np.array(o["agent_energy"], copy=True), cell_heat=np.array(o["cell_heat"]))
                o["agent_energy"][i] -= c
                y, x = o["agent_pos"][i]
                o["cell_heat"][y, x] += c
            return o, e
        return O.cost_local(fake, cfg, params, s, a, u, i)["kind"] == "fail"
    if kind == "utterance_heat_on_neighbour":
        def fake(cfg_, p_, s_, a_, u_):
            o, e = B.step_envfree(cfg_, p_, s_, a_, u_)
            if np.asarray(u_)[i].any():
                o = dict(o, cell_heat=np.array(o["cell_heat"], copy=True))
                y, x = o["agent_pos"][i]
                o["cell_heat"][(y + 1) % cfg_.height, x] += 1
            return o, e
        return O.cost_local(fake, cfg, params, s, a, u, i)["kind"] == "fail"
    if kind == "non_energy_change_outside_cone":
        y0, x0 = (int(v) for v in np.asarray(s["agent_pos"])[i])
        far = [(y, x) for y in range(cfg.height) for x in range(cfg.width)
               if max(abs(y - y0), abs(x - x0)) > O.CONE + 1 and int(s["cell_terrain"][y, x]) != 1]
        if not far:
            return None

        def fake(cfg_, p_, s_, a_, u_):
            o, e = B.step_ref(cfg_, p_, s_, a_, u_)
            if np.asarray(u_)[i].any():
                o = dict(o, cell_excite=np.array(o["cell_excite"], copy=True))
                o["cell_excite"][far[0]] = 1 - int(o["cell_excite"][far[0]] == 1)
            return o, e
        return O.cost_full(fake, cfg, params, s, a, u, i)["kind"] == "fail"
    raise ValueError(kind)


# ---------------------------------------------------------------------------------------------- C7 phase
def power_controls_v3(ctx: Context, B, plan: dict, units: list, designed: list) -> list[dict]:
    k = K_PER_KIND[ctx.scale]
    events = applicable_events(units, designed)
    rows = []
    chosen_by_unit: dict = defaultdict(list)
    for j, kind in enumerate(FAULT_KINDS):
        evs = events[kind]
        picks = choose_events(len(evs), k, j)
        if kind == "mark_erased_after_restore":
            for pi in picks:
                _, variant, _ = evs[pi]
                r = V2.run_d3(variant, B, os.path.join(str(ctx.raw_dir), "power", f"v{variant}"), erase_mark=True)
                rp = r.get("replay") or {}
                rows.append({"kind": kind, "unit": f"D3 v{variant}", "tick": rp.get("to_tick"), "event_index": pi,
                             "applicable_events": len(evs),
                             "detected": bool(rp.get("hash_equal")) and rp.get("perceives_after_restore") is False})
            continue
        for pi in picks:
            ui, t, sp = evs[pi]
            chosen_by_unit[ui].append((t, kind, sp, pi, len(evs)))
    for ui, items in sorted(chosen_by_unit.items()):
        u = units[ui]
        cfg = V2.build_cfg(u["config"])
        params, s0 = load_world(os.path.join(ctx.raw_dir, u["world_file"]), cfg)
        tr = np.load(os.path.join(ctx.raw_dir, u["trajectory_file"]))
        want = defaultdict(list)
        for t, kind, sp, pi, n in items:
            want[t].append((kind, sp, pi, n))
        s = s0
        for t in range(max(want) + 1):
            a, ut = tr["actions"][t], tr["utter"][t]
            turns: list = []
            with V2.transfer_probe(cfg, turns):
                s1, ev = B.step_ref(cfg, params, s, a, ut)
            for kind, sp, pi, n in want.get(t, []):
                det = inject(kind, B, cfg, params, s0, s, a, ut, s1, ev, turns, sp)
                rows.append({"kind": kind, "unit": u["trajectory_file"], "tick": t, "event_index": pi,
                             "applicable_events": n, "speaker": sp if sp >= 0 else None,
                             "detected": bool(det) if det is not None else False,
                             "not_applicable_at_replay": det is None})
            s = s1
    counts = {kind: len(events[kind]) for kind in FAULT_KINDS}
    for r in rows:
        r.setdefault("applicable_events", counts[r["kind"]])
    rows.append({"kind": "_applicable_counts", "counts": counts, "k": k})
    return rows


def c7_criterion(ctx: Context, power: list) -> dict:
    k = K_PER_KIND[ctx.scale]
    counts = next((r["counts"] for r in power if r.get("kind") == "_applicable_counts"), {})
    inj = [r for r in power if r.get("kind") in FAULT_KINDS]
    per = {}
    for kind in FAULT_KINDS:
        rk = [r for r in inj if r["kind"] == kind]
        det = sum(1 for r in rk if r["detected"])
        per[kind] = {"applicable": int(counts.get(kind, 0)), "injected": len(rk), "detected": det,
                     "pass": len(rk) >= k and det == len(rk),
                     "coverage_fail": int(counts.get(kind, 0)) < k}
    ok = all(v["pass"] for v in per.values())
    return criterion("E7v3.C7", f"checker power: for each of the 10 fault kinds at least {k} injections drawn among the "
                                "applicable events of the run, each reported at its tick; a kind with fewer applicable "
                                "events fails (coverage)", {"per_kind_min": k, "kinds": len(FAULT_KINDS)},
                     {"injected": len(inj), "detected": sum(1 for r in inj if r["detected"]),
                      "kinds_passing": sum(1 for v in per.values() if v["pass"])},
                     ok, per_kind=per)


def run(ctx: Context, backends=None) -> dict:
    return V2.run_common(ctx, backends, version=VERSION, prefix="E7v3", plans=PLANS, seeds_full=SEED_BASE,
                         seeds_pilot=PILOT_SEED_BASE, record_applicable=True, power_fn=power_controls_v3,
                         c7_fn=c7_criterion)


__all__ = ["VERSION", "SEED_BASE", "PILOT_SEED_BASE", "PLANS", "K_PER_KIND", "choose_events", "applicable_events",
           "inject", "power_controls_v3", "c7_criterion", "run", "check_prerequisites"]

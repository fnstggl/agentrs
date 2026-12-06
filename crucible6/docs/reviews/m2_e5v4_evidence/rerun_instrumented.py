"""Re-execute the registered E5/v4 procedure for given designed variants from a fresh clone at db901cb92 (same calls as
the CLI), instrumented, compare with RAW, and probe the sensitivity of the D6-21 outcome.
* TrackDWorld.tick chaining (no state edits between ticks), action kinds, plain ref.step replay of construction;
* full per-variant result vs RAW e5v4_evidence.json["full"][v] (wall-clock fields dropped);
* sensitivity (composite, excise): per-tick cumulative target reactions of the factual branch, the test and every
  placebo; the placebo effects at shorter horizons (where the factual has not yet saturated); and a dose-response
  check: excise the placebo AND k reactant units from the chamber (k = 1..3) -> measured effect must equal k.
usage: rerun_instrumented.py RAW_e5v4_evidence.json VARIANT[,VARIANT...]"""
import hashlib, json, sys, collections
import numpy as np
import crucible6
assert "tmp-r3" in crucible6.__file__, crucible6.__file__
from crucible6 import ref
from crucible6.artifacts import probe as PR
from crucible6.artifacts.backends import ref_backend
from crucible6.artifacts.trackd import driver as D
from crucible6.artifacts.trackd.design import MachineLayout, find_design
from crucible6.artifacts.trackd.machine import run_machine_scenario
from crucible6.artifacts.trackd.worlds import designed_world

def h(s):
    m = hashlib.sha256()
    for k in sorted(s):
        a = np.ascontiguousarray(np.asarray(s[k])); m.update(k.encode() + str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
    return m.hexdigest()
worlds, kinds, viol, calls = [], collections.Counter(), [], []
oi, ot, of = D.TrackDWorld.__init__, D.TrackDWorld.tick, D.TrackDWorld.fork
def init(self, be, st, *a, **k):
    oi(self, be, st, *a, **k); self._l = h(self.state); self._s0 = {x: np.array(y, copy=True) for x, y in self.state.items()}; self._log = []; worlds.append(self)
def tick(self, acts):
    if h(self.state) != self._l: viol.append(int(self.state["tick"]))
    for a in np.asarray(acts, np.int32): kinds[self.spec.decode(int(a))[0]] += 1
    ev = ot(self, acts); self._l = h(self.state); self._log.append(np.asarray(acts, np.int32).copy()); return ev
def fork(self):
    w = of(self); w._l = h(w.state); w._s0 = {x: np.array(y, copy=True) for x, y in w.state.items()}; w._log = []; worlds.append(w); return w
D.TrackDWorld.__init__, D.TrackDWorld.tick, D.TrackDWorld.fork = init, tick, fork
orig_pdt = PR.placebo_distribution_test
def pdt(backend, state0, F, placebos, actions, horizon, **kw):
    calls.append(dict(backend=backend, state0={k: np.array(v, copy=True) for k, v in state0.items()}, F=np.array(F), placebos=[np.array(P) for P in placebos],
                      actions=np.array(actions), horizon=horizon, kw=kw))
    return orig_pdt(backend, state0, F, placebos, actions, horizon, **kw)
PR.placebo_distribution_test = pdt

raw = json.load(open(sys.argv[1]))
def strip(x):
    if isinstance(x, dict): return {k: strip(v) for k, v in x.items() if k not in ("wall_s", "design_wall_s")}
    if isinstance(x, list): return [strip(v) for v in x]
    return x
def canon(x): return json.loads(json.dumps(x, sort_keys=True, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
def cum_target(be, s0, F, mode, N, seq, r):
    rep = PR.run_branches(be, s0, F, mode, N, seq, keep_series=False)
    # rerun manually to get per-tick target counts for both branches
    a, b = {k: np.array(v, copy=True) for k, v in s0.items()}, PR.removal(be, s0, F, mode)[0]
    ca, cb, ta, tb = [], [], 0, 0
    for k in range(N):
        a, ea = be.step(a, seq[k]); b, eb = be.step(b, seq[k])
        ta += int(np.asarray(ea["rx_cell_count"])[r] + np.asarray(ea["rx_agent_count"])[r]); tb += int(np.asarray(eb["rx_cell_count"])[r] + np.asarray(eb["rx_agent_count"])[r])
        ca.append(ta); cb.append(tb)
    return np.array(ca), np.array(cb)
report = {}
for v in sys.argv[2].split(","):
    worlds.clear(); kinds.clear(); viol.clear(); calls.clear()
    cfg, params, state, info = designed_world(v)
    be = ref_backend(cfg, params)
    lay = info.get("layout") or MachineLayout()
    design = find_design(be, state, lay, exclude_mobile=True)
    res = run_machine_scenario(be, state, design, lay, supply=info["supply"], horizon=64, procedure="E5/v4")
    res["world"] = {"variant": v, "dev": bool(info.get("dev")), "setup": info["setup"], "species": info["species"],
                    "layout": lay.to_json(), "cfg_json": cfg.to_json()}
    diffs = []
    def walk(a, b, p=""):
        if isinstance(a, dict) and isinstance(b, dict):
            for k in set(a) | set(b): walk(a.get(k), b.get(k), p + "/" + k)
        elif a != b: diffs.append(p)
    walk(canon(strip(res)), canon(strip(raw["full"][v])))
    main = worlds[0]
    s = main._s0
    for a in main._log: s, _ = ref.step(cfg, params, s, a)
    replay_ok = h(s) == h(main.state)
    # sensitivity on the composite/excise D6-21 call (the call whose F has 9 cells and mode excise)
    comp = [c for c in calls if c["kw"].get("mode") == "excise" and int(c["F"].sum()) == 9][0]
    r, N, seq, s0 = comp["kw"]["reaction"], comp["horizon"], comp["actions"], comp["state0"]
    fa, fb = cum_target(be, s0, comp["F"], "excise", N, seq, r)
    t_sat = int(np.argmax(fa >= fa[-1])) + 1
    pcurves = [cum_target(be, s0, P, "excise", N, seq, r) for P in comp["placebos"]]
    max_cum_gap = [int(np.max(np.abs(a - b))) for a, b in pcurves]
    horizons = [h_ for h_ in (16, 24, 32, 40, 48, 64) if h_ <= N]
    eff_at = {h_: [int(abs(a[h_ - 1] - b[h_ - 1])) for a, b in pcurves] for h_ in horizons}
    test_at = {h_: int(abs(fa[h_ - 1] - fb[h_ - 1])) for h_ in horizons}
    # dose response: placebo 0 plus k reactant units removed from the first chamber cell
    X = next(int(k) for k, n in design.chamber_units.items() if params["rx_reactants"][r][int(k)] > 0)
    dose = {}
    for kk in (1, 2, 3):
        s_mod = {k: np.array(v, copy=True) for k, v in s0.items()}
        c1 = tuple(lay.chamber[0]) if not hasattr(lay, "chamber_cells") else tuple(lay.chamber[0])
        # the reviewer edits only the COUNTERFACTUAL start (analysis, not evidence): remove kk units of reactant X
        a_, _ = cum_target(be, s0, np.zeros_like(comp["F"]), "excise", N, seq, r)
        b0 = PR.removal(be, s0, comp["placebos"][0], "excise")[0]
        b0["cell_matter"][c1][X] -= kk
        tb, bb = 0, b0
        for k in range(N):
            bb, eb = be.step(bb, seq[k]); tb += int(np.asarray(eb["rx_cell_count"])[r] + np.asarray(eb["rx_agent_count"])[r])
        dose[kk] = int(a_[-1] - tb)
    report[v] = {"identical_to_raw": not diffs, "differing_fields": sorted(diffs)[:15], "ticks_checked": int(sum(len(w._log) for w in worlds)),
                 "state_edits_between_ticks": viol, "action_kinds": dict(kinds), "construction_replay_equal": replay_ok,
                 "construction_ticks": len(main._log),
                 "sensitivity_composite_excise": {"factual_total": int(fa[-1]), "factual_saturation_tick": t_sat,
                     "factual_cumulative_at": {h_: int(fa[h_ - 1]) for h_ in horizons}, "test_effect_at": test_at,
                     "placebo_effects_at_horizon": eff_at, "placebo_max_cumulative_gap_any_tick": max_cum_gap,
                     "dose_response_effect_for_k_units_removed_plus_placebo0": dose}}
    print(v, json.dumps(report[v])[:1500], flush=True)
json.dump(report, open("/tmp/claude-0/-workspace/041b8c6f-3695-4bfb-8274-cb7d9bd54777/scratchpad/e5v4_rerun.json", "w"), indent=1, default=str)

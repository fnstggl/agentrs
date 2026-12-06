"""Re-execute the registered E3/E4/E5 procedure for the given variants from a fresh clone at c2581a8f9, with
instrumentation, and compare with the RAW evidence:
* every TrackDWorld.tick: the state handed to ref.step must be bit-identical to the state the previous tick produced
  (or to the world's setup state for its first tick) -> any edit of the evidenced world between ticks is caught;
* every action id decoded through the contract's spec.decode; the set of action kinds used is reported;
* the main construction world's actions_log is replayed from its setup state with plain crucible6.ref.step and must
  reach its final state bit for bit;
* the full per-variant result is compared with RAW e345_evidence.json["full"][variant] (wall-clock fields dropped);
* the null removal is checked to be the identity in every mode, and the unbond loose-matter placebo is checked to be
  identical to the null (no bonds on loose matter).
usage: rerun_instrumented.py RAW_e345_evidence.json VARIANT[,VARIANT...]"""
import hashlib, json, sys, collections
import numpy as np
import crucible6
assert "tmp-r2" in crucible6.__file__, crucible6.__file__
from crucible6 import ref
from crucible6.artifacts.trackd import driver as D, __main__ as TM
from crucible6.artifacts import probe as PR

def h(s):
    m = hashlib.sha256()
    for k in sorted(s):
        a = np.ascontiguousarray(np.asarray(s[k])); m.update(k.encode() + str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
    return m.hexdigest()

worlds, kinds, violations = [], collections.Counter(), []
orig_init, orig_tick, orig_fork = D.TrackDWorld.__init__, D.TrackDWorld.tick, D.TrackDWorld.fork
def init(self, backend, state, *a, **k):
    orig_init(self, backend, state, *a, **k)
    self._rv_last = h(self.state); self._rv_s0 = {kk: np.array(v, copy=True) for kk, v in self.state.items()}
    self._rv_log = []; worlds.append(self)
def tick(self, actions):
    if h(self.state) != self._rv_last:
        violations.append({"world": id(self), "tick": int(self.state["tick"])})
    for a in np.asarray(actions, np.int32):
        kinds[self.spec.decode(int(a))[0]] += 1
    ev = orig_tick(self, actions)
    self._rv_last = h(self.state); self._rv_log.append(np.asarray(actions, np.int32).copy())
    return ev
def fork(self):
    w = orig_fork(self)
    w._rv_last = h(w.state); w._rv_s0 = {kk: np.array(v, copy=True) for kk, v in w.state.items()}; w._rv_log = []
    worlds.append(w)
    return w
D.TrackDWorld.__init__, D.TrackDWorld.tick, D.TrackDWorld.fork = init, tick, fork

raw = json.load(open(sys.argv[1]))
def strip(x):
    if isinstance(x, dict): return {k: strip(v) for k, v in x.items() if k not in ("wall_s", "design_wall_s")}
    if isinstance(x, list): return [strip(v) for v in x]
    return x
def canon(x): return json.loads(json.dumps(x, sort_keys=True, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
report = {}
for v in sys.argv[2].split(","):
    worlds.clear(); kinds.clear(); violations.clear()
    res = TM.run_variant(v, "ref", 64)
    mine, theirs = canon(strip(res)), canon(strip(raw["full"][v]))
    diffs = []
    def walk(a, b, p=""):
        if isinstance(a, dict) and isinstance(b, dict):
            for k in set(a) | set(b): walk(a.get(k), b.get(k), p + "/" + k)
        elif a != b: diffs.append(p)
    walk(mine, theirs)
    main = worlds[0]                      # the construction world created by run_machine_scenario
    be = main.be
    s = main._rv_s0
    for a in main._rv_log:
        s, _ = ref.step(be.cfg, be.params, s, a)
    replay_ok = h(s) == h(main.state)
    # null identity in every mode; loose-matter unbond placebo == null
    S = main.state
    Fz = np.zeros(S["cell_heat"].shape, bool)
    null_id = {m: h(PR.removal(be, S, Fz, m)[0]) == h(S) for m in ("unbond", "excise")}
    comp_id = res["E4"]["composite_id"]
    from crucible6.artifacts.trackd.machine import footprint
    F_comp = footprint(main.ts, comp_id)
    F_loose = PR.loose_matter_placebo(S, F_comp)
    loose_unbond_is_identity = h(PR.removal(be, S, F_loose, "unbond")[0]) == h(S)
    ys, xs = np.nonzero(F_loose); cy, cx = np.nonzero(F_comp)
    dist = int(min(max(abs(a - c), abs(b - d)) for a, b in zip(ys, xs) for c, d in zip(cy, cx))) if len(ys) else None
    pile = [tuple(c) for c in res["layout"]["pile"]]
    report[v] = {"identical_to_raw": not diffs, "differing_fields": sorted(diffs)[:20],
                 "worlds_instrumented": len(worlds), "ticks_checked": int(sum(len(w._rv_log) for w in worlds)),
                 "state_edits_between_ticks": violations, "action_kinds": dict(kinds),
                 "construction_replay_with_plain_ref_step_equal": replay_ok,
                 "construction_ticks_replayed": len(main._rv_log),
                 "null_removal_is_identity": null_id, "loose_unbond_placebo_is_identity": loose_unbond_is_identity,
                 "loose_placebo_cells": int(F_loose.sum()), "composite_cells": int(F_comp.sum()),
                 "loose_placebo_min_chebyshev_distance_to_composite": dist,
                 "inert_pile_cells": pile}
    print(v, json.dumps(report[v])[:700], flush=True)
json.dump(report, open("/tmp/claude-0/-workspace/041b8c6f-3695-4bfb-8274-cb7d9bd54777/scratchpad/e345_rerun.json", "w"), indent=1, default=str)

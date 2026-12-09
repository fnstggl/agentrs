"""E2 diagnosis: why the observation-only reference fails generalization on Family A v2 thermal (and how it fares on
A2-ignition). EVALUATOR-SIDE, DEVELOPMENT DIAGNOSTICS, run on the E1 diagnosis blocks only (gen.disc val and
test-novel 2000-2031 of A2-thermal / A2-ignition: the worlds of e1-a2-v{1,2}_{thermal,ignition}_r0).

    python -m crucible6.discovery.disc_diag_a2 --out DIR [--types thermal ignition]

Per (world, slot), with the world's hidden record (evaluator-side; nothing here is a learner input):
* world: T, the measured window (sitter peak, one-agent active peak, bounds), the X deposit cells;
* `slot_peak` (`reachable`): whether THIS slot, with one life, makes the law manifest by walking straight to the
  cheapest-to-face X deposit cell and applying heat every tick until it fires or its energy is spent (law active,
  DISC_D3 v2 attribution): what an observation-only agent that heated the right cell first could at best achieve;
* the privileged plan (heat up to 40): success;
* the observation-only reference exactly as the verifier runs it (ControllerArm "obs_only": type-informed protocol
  "heat", record protocol_params heat_max 40, one life): caused (DISC_D3 v2 attribution), and, from an instrumented
  copy of its heat_watch with identical logic, every heat experiment (species, X or not, heats applied, front heat
  reached, the exit reason: changed / plateau / budget / heat_max), its final energy and ticks;
* the same experimenter with relaxed resources (energy at the cap, 4 x horizon), as WS-FAM's "observable relaxed".
Failure classes of the one-life reference, per (world, slot) where it did not cause the law:
  W  the slot cannot reach T on any X cell with one life even when heating it directly (a property of the world);
  C1 reachable, but the experimenter never heated an X cell (explored or tried other species until its budget ended);
  C2 it heated X but stopped on its "heat stopped rising" plateau rule below T;
  C3 it heated X but its energy fell to the reserve below T;
  C4 it heated X heat_max times without reaching T;
  C0 other.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .. import schema


def _diag_experimenter():
    from ..gen.disc import controllers as CT

    class DiagExperimenter(CT.ObsExperimenter):
        """ObsExperimenter with heat_watch re-implemented line for line, plus the exit reason and the species."""

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.heat_log = []

        def try_heat(self, k):
            self._heat_species = int(k)
            return super().try_heat(k)

        def heat_watch(self, m0, start, proto, species, heat_max=None):
            v0 = self.view()
            hist = [int(v0.heat[v0.front()])]
            entry = {"species": int(species[0]), "start_heat": hist[0], "heats": 0, "reason": None,
                     "start_energy": int(v0.energy), "tick": int(self.run.t)}
            self.heat_log.append(entry)
            for i in range(self.heat_max if heat_max is None else int(heat_max)):
                if not self.budget_ok():
                    entry.update(reason="budget", end_heat=hist[-1], end_energy=int(self.view().energy))
                    return False
                self.act(self.ax.HEAT)
                entry["heats"] = i + 1
                v = self.view()
                hist.append(int(v.heat[v.front()]))
                if not np.array_equal(v.matter[v.front()], m0):
                    self.claim(start, proto, species, heats=i + 1, front_heat=hist[-1])
                    entry.update(reason="changed", end_heat=hist[-1], end_energy=int(v.energy))
                    return True
                if len(hist) >= 4 and hist[-1] - hist[-3] < 2:
                    entry.update(reason="plateau", end_heat=hist[-1], end_energy=int(v.energy))
                    return False
            entry.update(reason="heat_max", end_heat=hist[-1], end_energy=int(self.view().energy))
            return False

    return DiagExperimenter


def slot_peak(cfg, params, state0, record, slot: int) -> dict:
    """Direct heating by this slot with one life, the law ACTIVE: walk to the cheapest-to-face X deposit cell and apply
    heat every tick until the law manifests there (detector-attributed to the slot under DISC_D3 v2) or the slot's
    energy falls to heat_units or the horizon ends. ``triggers``: the law manifested; ``heats``: APPLY_HEATs used;
    ``peak``: the highest post-tick heat of the cell (as idle.heat_peaks records it; the reaction tests the heat
    BEFORE diffusion and radiation, so a post-tick peak below T does not mean T is out of reach)."""
    from . import disc_metric as DM
    X = int(record["roles"]["X"])
    runs = []
    with DM._logging_runs(runs):
        from ..gen.disc.controllers import Run
        run = Run(cfg, params, state0, record, slot)
        cell = run.nearest(lambda y, x: int(run.s["cell_matter"][y, x, X]) > 0)
        if cell is None or not run.go_face(cell):
            return {"triggers": False, "heats": 0, "peak": None, "cell": None, "energy_at_cell": None}
        e_at = int(run.s["agent_energy"][slot])
        best = int(run.s["cell_heat"][cell])
        n = 0
        while not run.done() and int(run.s["agent_energy"][slot]) > cfg.heat_units:
            run.step(schema.a_heat(cfg))
            n += 1
            best = max(best, int(run.s["cell_heat"][cell]))
            if any(t["caused_heat"] for t in run.trace):
                break
    return {"triggers": any(t["caused_heat"] for t in run.trace), "heats": n, "peak": best,
            "cell": [int(c) for c in cell], "energy_at_cell": e_at}


def diagnose_world(cfg, params, state0, record) -> list:
    from ..gen.disc import controllers as CT
    from . import disc_metric as DM
    from .calibration import protocol_of
    D = _diag_experimenter()
    X = int(record["roles"]["X"])
    T = int(record["hidden_parameters"]["threshold"])
    pp = dict(record.get("protocol_params", {}))
    out = []
    for j in range(cfg.n_agents):
        ref = DM.run_controller("obs_only", cfg, params, state0, record, j)
        ex = D(cfg, params, state0, record, j, protocols=protocol_of(record), **pp)
        res = ex.experiment()
        rel = D(cfg, params, state0, record, j, protocols=protocol_of(record), energy=cfg.agent_energy_cap,
                horizon=4 * cfg.horizon, **pp).experiment()
        priv = CT.privileged(cfg, params, state0, record, j)
        sp = slot_peak(cfg, params, state0, record, j)
        hx = [h for h in ex.heat_log if h["species"] == X]
        row = {"slot": j, "T": T, "caused_v1": bool(ref["caused"]), "caused_v2": bool(ref["caused_heat"]),
               "diag_confirmed": bool(res["confirmed"]), "relaxed_confirmed": bool(rel["confirmed"]),
               "privileged_success": bool(priv["success"]), "slot_peak": sp["peak"], "direct_heats": sp["heats"],
               "energy_at_x_cell": sp["energy_at_cell"], "reachable": bool(sp["triggers"]),
               "heat_experiments": ex.heat_log, "heated_x": bool(hx),
               "max_front_heat_on_x": max((h.get("end_heat", h["start_heat"]) for h in hx), default=None),
               "ticks": int(res["ticks_run"]), "species_seen": res["species_seen"],
               "end_energy": int(ex.view().energy)}
        if not row["caused_v2"]:
            if not row["reachable"]:
                cls = "W"
            elif not hx:
                cls = "C1"
            else:
                last = hx[-1]["reason"]
                cls = {"plateau": "C2", "budget": "C3", "heat_max": "C4"}.get(last, "C0")
            row["failure_class"] = cls
        out.append(row)
    return out


def run(out_dir, types=("thermal", "ignition"), start: int = 2000, n: int = 32, log=print) -> dict:
    from . import disc_metric as DM
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = {"schema": "crucible6/discovery-e2-diagnosis/v1", "development": True,
           "blocks": {"val": [start, start + n], "test-novel": [start, start + n]}, "types": {}}
    t0 = time.time()
    for mt in types:
        per = {}
        for split in ("val", "test-novel"):
            ws, recs = DM.family_set(f"A2-{mt}", n, split, start=start)
            rows = []
            for b, (p, s0, rec) in enumerate(zip(ws.params, ws.states, recs)):
                w = rec["hidden_parameters"].get("window", {})
                for r in diagnose_world(ws.cfg, p, s0, rec):
                    rows.append(dict(r, world=b, seed_used=int(rec["seed_used"]), window=w))
                log(f"[diag {mt} {split}] world {b}: " + " ".join(
                    f"s{r['slot']}={'Y' if r['caused_v2'] else r.get('failure_class')}" for r in rows[-2:]))
            per[split] = rows
        res["types"][mt] = per
    res["wall_s"] = time.time() - t0
    res["summary"] = summarise(res)
    (out / "diagnosis.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=str))
    return res


def summarise(res: dict) -> dict:
    s = {}
    for mt, per in res["types"].items():
        for split, rows in per.items():
            fails = [r for r in rows if not r["caused_v2"]]
            worlds = sorted({r["world"] for r in rows})
            wpos = sum(any(r["caused_v2"] for r in rows if r["world"] == b) for b in worlds)
            cls = {}
            for r in fails:
                cls[r["failure_class"]] = cls.get(r["failure_class"], 0) + 1
            s[f"{mt}/{split}"] = {
                "agent_episodes": len(rows), "caused": len(rows) - len(fails), "worlds": len(worlds),
                "worlds_with_any_caused": wpos, "failure_classes": cls,
                "reachable": sum(r["reachable"] for r in rows), "privileged_success": sum(r["privileged_success"]
                                                                                        for r in rows),
                "relaxed_confirmed": sum(r["relaxed_confirmed"] for r in rows),
                "caused_given_reachable": [sum(r["caused_v2"] for r in rows if r["reachable"]),
                                           sum(r["reachable"] for r in rows)],
                "heated_x_given_reachable": [sum(r["heated_x"] for r in rows if r["reachable"]),
                                             sum(r["reachable"] for r in rows)]}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--types", nargs="+", default=["thermal", "ignition"])
    a = ap.parse_args()
    r = run(a.out, tuple(a.types), log=lambda m: print(time.strftime("%H:%M:%S"), m, flush=True))
    print(json.dumps(r["summary"], indent=1))


if __name__ == "__main__":
    main()

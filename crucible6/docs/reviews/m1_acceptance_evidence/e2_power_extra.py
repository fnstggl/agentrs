"""Power of the 14 E2 checks that have no preregistered injected-fault control: apply a targeted fault to a copy of a
real transition and record which checks fire."""
import copy, json
import numpy as np
from crucible6 import ref, schema
from crucible6.evalx import worlds as W
from crucible6.evalx.invariants import TransitionChecker
from crucible6.evalx.policies import ChemistPolicy
cfg = W.CONFIGS["default"]
w = W.generate("default", 2000001)
p, s0 = w["params"], w["state0"]
pol = ChemistPolicy(cfg, p, 2000030)
chk = TransitionChecker(cfg, p, s0)
s = s0
target = None
for t in range(400):
    a = np.asarray(pol(s), np.int32)
    sn, ev = ref.step(cfg, p, s, a)
    alive_p, alive_n = s["agent_alive"] == 1, sn["agent_alive"] == 1
    if alive_n.sum() >= 2 and (~alive_p).sum() >= 1 and target is None and t > 5:
        target = (s, a, sn, ev)
        break
    assert chk.check(s, a, sn, ev) == []
    s = sn
sp, a, sn0, ev0 = target
alive = np.flatnonzero(sn0["agent_alive"] == 1); dead = np.flatnonzero((sp["agent_alive"] == 0) & (sn0["agent_alive"] == 0))
rock = np.argwhere(sn0["cell_terrain"] == schema.TERRAIN_ROCK); floor = np.argwhere(sn0["cell_terrain"] != schema.TERRAIN_ROCK)
i, j = int(alive[0]), int(dead[0])
def F(name):
    sn = {k: np.array(v, copy=True) for k, v in sn0.items()}; ev = {k: np.array(v, copy=True) for k, v in ev0.items()}
    if name == "rock_holds_no_matter": sn["cell_matter"][tuple(rock[0])][0] += 1; sn["cell_matter"][tuple(floor[0])][0] -= 1 if sn["cell_matter"][tuple(floor[0])][0] > 0 else 0
    elif name == "agents_in_bounds": sn["agent_pos"][i] = (-1, 0)
    elif name == "tick_increment": sn["tick"] = np.int64(int(sn["tick"]) + 1)
    elif name == "terrain_static": y, x = floor[0]; sn["cell_terrain"][y, x] = 2 if sn["cell_terrain"][y, x] == 0 else 0
    elif name == "dead_agents_inert": sn["agent_dir"][j] = (sn["agent_dir"][j] + 1) % 4
    elif name == "death_events_consistent": ev["died"][i] = 1
    elif name == "energy_cap": d = cfg.agent_energy_cap + 1 - int(sn["agent_energy"][i]); sn["agent_energy"][i] += d; sn["agent_last_denergy"][i] += d; y, x = floor[0]; sn["cell_heat"][y, x] -= d
    elif name == "turn_rules": sn["agent_dir"][i] = (sn["agent_dir"][i] + 2) % 4
    elif name == "signal_rules": sn["agent_signal"][i] = 0 if sn["agent_signal"][i] else 1
    elif name == "action_record": sn["agent_last_ok"][i] = 1 - sn["agent_last_ok"][i]
    elif name == "denergy_rule": sn["agent_last_denergy"][i] += 1
    elif name == "events_nonnegative": ev["rx_cell_count"] = ev["rx_cell_count"].copy(); ev["rx_cell_count"][0] = -1
    elif name == "ledger_atoms_out": sn["ledger_atoms_out"] = sn["ledger_atoms_out"] + 1
    elif name == "dead_agent_energy": sn["agent_energy"][j] = 5; y, x = floor[0]; sn["cell_heat"][y, x] -= 5
    return sn, ev
out = {}
for name in ["rock_holds_no_matter", "agents_in_bounds", "tick_increment", "terrain_static", "dead_agents_inert",
             "dead_agent_energy", "death_events_consistent", "energy_cap", "turn_rules", "signal_rules", "action_record",
             "denergy_rule", "events_nonnegative", "ledger_atoms_out"]:
    c2 = copy.copy(chk); c2.coverage = __import__("collections").Counter()
    sn, ev = F(name)
    try:
        out[name] = c2.check(sp, a, sn, ev)
    except Exception as e:
        out[name] = f"EXCEPTION {type(e).__name__}: {e}"
print(json.dumps({"tick": int(sp["tick"]), "fired": out}, indent=1))

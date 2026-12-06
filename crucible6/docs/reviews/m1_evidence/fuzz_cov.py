import sys, numpy as np
sys.path.insert(0, "tests")
import test_review_equivalence as T
from crucible6 import ref, schema
from crucible6.jaxb import oracle
cov = {}
extra = {"death_on_heavy_cell": 0, "source_on_alive_agent_cell": 0, "cap_excess_ticks": 0, "mobile_next_to_rock": 0}
for i in range(400):
    r0 = np.random.default_rng([99, i])
    ws, ss = int(r0.integers(0, 256)), int(r0.integers(0, 2**32))
    modes = r0.integers(0, 7, 6).tolist()
    r = np.random.default_rng(ss)
    p = T._params(ws, r); s = T._state(p, r)
    mass = p["species_mass"].astype(np.int64)
    for m in modes:
        a = T._actions(r, m)
        oracle.step(T.CFG, p, s, a, coverage=cov)
        s1, e = ref.step(T.CFG, p, s, a)
        heavy = (s1["cell_matter"].astype(np.int64) @ mass) >= T.CFG.solid_mass
        for j in np.flatnonzero(e["died"]):
            y, x = s1["agent_pos"][j]; extra["death_on_heavy_cell"] += int(heavy[y, x])
        t = int(s["tick"])
        for k in range(p["src_species"].shape[0]):
            if (t + int(p["src_phase"][k])) % int(p["src_period"][k]) == 0:
                for j in range(T.CFG.n_agents):
                    if s1["agent_alive"][j] and tuple(s1["agent_pos"][j]) == (p["src_y"][k], p["src_x"][k]):
                        extra["source_on_alive_agent_cell"] += 1
        rock = s["cell_terrain"] == schema.TERRAIN_ROCK
        mob = p["species_mobility"] > 0
        nb = np.zeros_like(rock); nb[1:] |= rock[:-1]; nb[:-1] |= rock[1:]; nb[:, 1:] |= rock[:, :-1]; nb[:, :-1] |= rock[:, 1:]
        extra["mobile_next_to_rock"] += int(((s["cell_matter"][:, :, mob].sum(-1) > 0) & nb & ~rock).sum() > 0)
        s = s1
print({k: v for k, v in sorted(cov.items())})
print(extra)

"""Passive chance pathways (gen.disc.idle; lead request after WS-DX's finding): agents present but only WAITing, and a
sitter idling on / next to a law's matter. Development seeds only."""
from __future__ import annotations

from crucible6.gen import disc
from crucible6.gen.disc import idle


def test_idle_checks_structure_and_d_hearth_primary_not_passive():
    w = disc.generate("D-hearth", disc.dev_seeds("D-hearth", 1)[0])
    r = idle.idle_checks(w, max_targets=2)
    R = len(w.record["laws"])
    assert len(r["wait_only"]["fired"]) == R and len(r["sitter"]["law_fired_any"]) == R
    assert r["sitter"]["cases"] == 2 * w.cfg.n_agents * 2 and r["sitter"]["reached"] >= 1
    # the hearth's function (law 1) is never reached passively; its threshold lies above active heating
    assert not r["wait_only"]["primary"] and not r["sitter"]["primary_any"]
    assert r["sitter"]["peak_heat_max"] < w.record["hidden_parameters"]["process_threshold"]
    s = idle.summarise([r], R)
    assert s["n_worlds"] == 1 and s["sitter_primary"]["k"] == 0


def test_targets_hold_law_matter():
    w = disc.generate("E-catmix", disc.dev_seeds("E-catmix", 1)[0])
    sp = set(idle._law_species(w.record))
    for (y, x) in idle.targets(w):
        assert any(int(w.state0["cell_matter"][y, x, k]) > 0 for k in sp)

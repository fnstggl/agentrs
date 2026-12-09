"""WS-STAT round 2 (docs/STAT_C6SCI3_A2.md): the Family A v2 bank under the DISC_D3 v2 heat attribution."""
import json

import numpy as np
import pytest

from crucible6.statval import a2_bank as AB

PLUMB = 41000                    # plumbing block, outside the bank block 60000-63999


def test_block_is_enforced(tmp_path):
    with pytest.raises(ValueError):
        AB.A2BankBuilder(tmp_path, "intake", start=50000)
    AB.A2BankBuilder(tmp_path, "intake")                 # the declared block is accepted (nothing is built)


def test_v2_declaration_is_present():
    d, sha = AB.disc_d3_v2()
    assert d["heat_attribution"]["look_back_ticks"] == 16 and len(sha) == 64


def _small(tmp_path, mtype, candidates=True):
    over = {"n_worlds": 3, "start": PLUMB, "random_seeds_fresh": [1000, 1001], "random_seeds_other": [1000],
            "passive_random_seeds": [1000], "lab_chunk": 2}
    return AB.A2BankBuilder(tmp_path, mtype, candidates=candidates, cfg_override=over, log=lambda *a: None)


def test_a2_bank_mixing_with_passive_parts(tmp_path):
    from crucible6.statval.models import Bank
    B = _small(tmp_path, "mixing")
    assert B.run() and all(B.checks.values())
    assert B.V.attr == "v2" and getattr(B.V.det, "stateful", False)
    p = B.finalize()
    z = np.load(p)
    for k in ("R", "RA", "RK", "RV", "RU", "WT", "O", "OA", "P", "RP", "OP", "OPA", "SP", "SPA", "LAB"):
        assert k in z.files, k
    assert z["R"].shape == (3, 8, 2) and z["RP"].shape == (3, 4, 2) and z["SP"].shape == (3, 2)
    man = json.loads((tmp_path / "a2bank" / "bank_mixing.manifest.json").read_text())
    assert man["candidate_sources"] == "built" and man["sets"]["attribution"] == "v2"
    assert man["sets"]["family"] == "A2-mixing"
    Bank(p)                                               # round-1 loader reads it (candidate sources present)


def test_a2_bank_holds_candidate_sources(tmp_path):
    B = _small(tmp_path, "ignition", candidates=False)
    assert "obs_fresh" not in B.parts() and "replay_obs" not in B.parts() and not B.passive_parts()
    assert B.run()
    B.finalize()
    man = json.loads((tmp_path / "a2bank" / "bank_ignition.manifest.json").read_text())
    assert man["candidate_sources"].startswith("PENDING") and "O" not in man["shapes"]
    # a heat type under v2: WAIT-only is never credited (body heat never counts)
    z = np.load(tmp_path / "a2bank" / "bank_ignition.npz")
    assert int(z["WT"].sum()) == 0

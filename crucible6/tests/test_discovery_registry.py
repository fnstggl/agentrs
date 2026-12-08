"""WS-DX: the two append-only discovery registries (directive Part III section 10; protocol section 7)."""
import json

import pytest

from crucible6.discovery import mechanism_fingerprint as MF
from crucible6.discovery.registry import (SECTION10_KEYS, Registry, RegistryError, discovery_id, interval,
                                          make_record, timeline)


def _fp(effect="agent_energy:+"):
    return MF.make("resource_acquisition", "agent_react", ["REACT", "carry>=reactants"], [effect])


def _rec(record_type="candidate", status="pending", level="D3", fp=None, learner="L", parents=(), **kw):
    fp = fp or _fp()
    ver = {"verdict": "VERIFIED", "checks": {"reproducibility": "PASS"}} if record_type == "verified" else None
    return make_record(discovery_id=discovery_id("x", learner, fp["law_key"], level, kw.pop("extra", "")),
                       learner_id=learner, architecture_commit="abc", discovery_level=level, fingerprint=fp,
                       checkpoint_hash="h", evaluation_seed_commitment="c", record_type=record_type,
                       verification=ver, verification_status=status, parent_discovery_ids=list(parents), **kw)


def test_records_have_exactly_the_section10_keys_in_order():
    r = _rec()
    assert list(r)[:len(SECTION10_KEYS)] == list(SECTION10_KEYS)
    assert set(r) == set(SECTION10_KEYS) | {"extension"}
    assert r["verification_status"] == "pending" and r["parent_discovery_ids"] == []
    assert set(r["extension"]["timeline"]) == {"first_occurrence", "first_deliberate_reproduction",
                                               "first_competent_checkpoint", "first_independent_verification"}
    with pytest.raises(RegistryError):
        _rec(not_a_section10_key=1)


def test_two_stores_and_their_refusals(tmp_path):
    reg = Registry(tmp_path / "r")
    reg.append_candidate(_rec())
    with pytest.raises(RegistryError):
        reg.append_candidate(_rec(status="verified"))                      # a new candidate is pending
    with pytest.raises(RegistryError):
        reg.append_verified(_rec())                                        # not a verified record
    with pytest.raises(RegistryError):
        reg.append_verified(_rec("verified", "verified", level="D0"))      # D0 is never knowledge
    cal = _rec("verified", "verified", calibration_reference=True)
    with pytest.raises(RegistryError):
        reg.append_verified(cal)                                           # calibration references never enter
    v = reg.append_verified(_rec("verified", "verified"))
    with pytest.raises(RegistryError):
        reg.append_verified(_rec("verified", "verified"))                  # same id twice
    with pytest.raises(RegistryError):                                     # D4 needs two verified parents
        reg.append_verified(_rec("verified", "verified", level="D4", fp=_fp("x"), parents=[v["discovery_id"]]))
    with pytest.raises(RegistryError):
        reg.append_verified(_rec("verified", "verified", level="D4", fp=_fp("x"),
                                 parents=[v["discovery_id"], "missing"]))
    out = reg.append_candidate(_rec("verification_outcome", "rejected", answers="cand-1"))
    assert reg.outcome_of("cand-1")["discovery_id"] == out["discovery_id"]
    assert reg.check() == {"candidates.jsonl": 2, "verified.jsonl": 1}


@pytest.mark.parametrize("tamper", ["edit", "delete", "reorder"])
def test_append_only_chain_detects_tampering(tmp_path, tamper):
    reg = Registry(tmp_path / "r")
    for i in range(3):
        reg.append_candidate(_rec(extra=str(i)))
    reg.check()
    path = tmp_path / "r" / "candidates.jsonl"
    lines = path.read_text().splitlines()
    if tamper == "edit":
        d = json.loads(lines[1])
        d["learner_id"] = "someone else"
        lines[1] = json.dumps(d, sort_keys=True, separators=(",", ":"))
    elif tamper == "delete":
        del lines[1]
    else:
        lines[0], lines[1] = lines[1], lines[0]
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(RegistryError):
        reg.check()


def test_registry_refuses_a_learner_readable_root(tmp_path):
    (tmp_path / "run").mkdir()
    with pytest.raises(RegistryError):
        Registry(tmp_path / "run" / "reg", learner_readable_roots=[tmp_path / "run"])


def test_timing_is_a_checkpoint_interval():
    cps = [{"id": "u1", "transitions": 1000}, {"id": "u2", "transitions": 3000}, {"id": "u3", "transitions": 10000}]
    assert interval(cps, 0) == {"checkpoint": "u1", "after_transitions": 0, "by_transitions": 1000}
    assert interval(cps, 2) == {"checkpoint": "u3", "after_transitions": 3000, "by_transitions": 10000}
    r = _rec("verified", "verified", verification_interval=[3000, 10000],
             timeline={"first_competent_checkpoint": interval(cps, 2)})
    assert r["verification_interval"] == [3000, 10000]
    assert r["first_observed_transition"] is None       # never invented: exact only from a training stream


def test_timeline_keeps_the_four_distinctions_apart():
    cps = [{"id": f"u{i}", "transitions": t} for i, t in enumerate((1_000, 3_000, 10_000, 30_000))]
    occ = {"run_id": "r", "tick": 17, "checkpoint": {"id": "u0", "transitions": 1_000}, "exact_transition": None}
    tl = timeline(cps, [False, True, True, True], [False, False, True, True], occ,
                  {"run": "verify-1", "at": "2026-12-08T12:00:00+00:00", "checkpoint": "u2"})
    assert tl["first_occurrence"]["tick"] == 17
    assert tl["first_deliberate_reproduction"] == {"checkpoint": "u1", "after_transitions": 1_000,
                                                   "by_transitions": 3_000}
    assert tl["first_competent_checkpoint"] == {"checkpoint": "u2", "after_transitions": 3_000,
                                                "by_transitions": 10_000}
    assert timeline(cps, [False] * 4, [False] * 4)["first_competent_checkpoint"] is None
    with pytest.raises(RegistryError):
        timeline(cps[::-1], [False] * 4, [False] * 4)
    assert _rec(timeline=tl)["extension"]["timeline"]["first_independent_verification"]["run"] == "verify-1"

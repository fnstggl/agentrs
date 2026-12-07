"""E12/v2 orchestrator (crucible6.evalx.proc_e12v2): plan properties and the comparison, without running units."""
import json
from pathlib import Path

import pytest

from crucible6.evalx import accept
from crucible6.evalx import proc_e12v2 as E

ALLOWED = set(range(24, 40)) | set(range(80, 96)) | set(range(48, 56))


def _cpus(s):
    a, b = (int(x) for x in s.split("-"))
    return set(range(a, b + 1))


@pytest.mark.parametrize("scale", ["full", "pilot", "quick"])
def test_plan_properties(scale):
    plan = E.PLANS[scale]
    us = E.unit_specs(plan)
    E.kill_plans(us)
    lanes = E.lanes(us, plan)
    again = E.unit_specs(plan)
    E.kill_plans(again)
    assert [u["kills"] for u in us] == [u["kills"] for u in again]                  # preregistered, deterministic
    for u in us:
        assert u["updates"] % u["ckpt_every"] == 0 and u["ckpt_every"] % u["chunk"] == 0
        assert u["updates"] // u["ckpt_every"] >= 2
        assert len(_cpus(u["cpus"])) == u["width"] and _cpus(u["cpus"]) <= ALLOWED
        assert {k["mode"] for k in u["kills"][:2]} == {"external", "internal"}
        assert u["kills"][0].get("stage") != "resume_loaded"
        assert all(k["mode"] == "external" or k["stage"] in E.INTERNAL_KINDS for k in u["kills"])
        if "c6_cpus" in u:
            assert u["c6_cpus"] != u["cpus"] and len(_cpus(u["c6_cpus"])) == u["width"]
    seeds = [u["seed"] for u in us]
    assert len(set(seeds)) == len(seeds)
    if scale == "full":
        assert all(12_000 <= s < 19_000 for s in seeds) and len(us) == 12
        stages = [k.get("stage") for u in us for k in u["kills"] if k["mode"] == "internal"]
        assert all(stages.count(k) >= 2 for k in E.INTERNAL_KINDS)
    else:
        assert all(s >= 19_000 for s in seeds)                                    # pilot seeds: development only
    assert all(c in E.LANES8 + E.LANES4 for c in lanes)


def test_accept_wires_both_versions():
    assert accept._module("E12", "E12/v2").VERSION == "E12/v2"
    assert accept._module("E12", "E12/v1").VERSION == "E12/v1"


def _dir(p: Path, files: dict):
    p.mkdir(parents=True)
    for n, b in files.items():
        (p / n).write_bytes(b)
    return p


def test_compare_whole_files_and_abandoned_rows(tmp_path):
    rows = b"".join(json.dumps({"x": i * 0.5, "update": i}).encode() + b"\n" for i in range(1, 5))
    files = {"curve.jsonl": rows, "state_00004.msgpack": b"S", "final.msgpack": b"F", "train.log": b"t1"}
    ref = _dir(tmp_path / "ref", files)
    run = _dir(tmp_path / "run", dict(files, **{"train.log": b"t2", "timing.jsonl": b"x"}))
    (run / "aside").mkdir()
    (run / "aside" / "0000-curve.jsonl").write_bytes(rows.split(b"\n")[2] + b"\n" + rows.split(b"\n")[3][:5])
    c = E.compare(ref, run, 4)
    assert c["c2_final_state"] and c["c3_curve"] and c["c4_all_files"] and c["c3_abandoned_ok"]
    assert c["abandoned_rows"] == 1
    (run / "aside" / "0001-curve.jsonl").write_bytes(b'{"x": 9.0, "update": 2}\n')
    assert not E.compare(ref, run, 4)["c3_abandoned_ok"]
    (run / "final.msgpack").write_bytes(b"G")
    c = E.compare(ref, run, 4)
    assert not c["c2_final_state"] and not c["c4_all_files"] and c["differ"] == ["final.msgpack"]


def test_kill_spec_bounds(tmp_path):
    u = {"updates": 160, "chunk": 10, "ckpt_every": 20}
    for st in E.INTERNAL_KINDS:
        for pos in (0.0, 0.5, 0.999):
            spec = E.kill_spec({"stage": st, "pos": pos, "part": 0.3}, u, tmp_path)
            name, k, frac = spec.split(":")
            assert name == st and int(k) >= 1 and 0 <= float(frac) <= 1
            if st == "mid_update":
                assert 4 <= int(k) <= 16

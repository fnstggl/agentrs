"""The book of costs: R000013/F39."""
import importlib.util
import os

import pytest

P = os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet", "costs.py")
spec = importlib.util.spec_from_file_location("costs", P)
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
THREE = {"prepare_h50": dict(target_steps=238518272, total_updates=363560960, made=363560960), "prepare_w50": dict(target_steps=123174912, total_updates=206274560, made=206274560), "prepare_q8": dict(target_steps=116293632, total_updates=188153856, made=188153856)}


def test_the_three_preparations_with_their_judging():
    r = C.report(THREE)
    b = r["books"]["preparing first editors"]
    assert r["total"] == b["updates"] == b["for_rejected"] == 757989376 and not b["training_only"]
    assert sum(x["judging"] for x in r["runs"].values()) == 280002560


def test_a_roster_changes_what_is_rejected_and_nothing_else():
    a, b = C.report(THREE), C.report(THREE, ["prepare_q8"])
    assert a["total"] == b["total"] and a["runs"] == b["runs"] and a["books"]["preparing first editors"]["for_rejected"] - b["books"]["preparing first editors"]["for_rejected"] == 188153856


def test_a_dropped_bench_is_refused_and_snapshots_are_not_added():
    with pytest.raises(C.Wrong):
        C.report({"prepare_q8": dict(THREE["prepare_q8"], total_updates=116293632)})
    assert C.report({**THREE, "prepare_h50at64": dict(target_steps=30000000)})["total"] == 757989376


def test_a_process_is_charged_once():
    f = {"attempt_run_a_0": dict(process="p", process_updates=10), "attempt_run_a_1": dict(process="p", process_updates=60), "lineages_a": dict(process="p", process_updates=110), "combine_x": dict(process="q", process_updates=40, updates=40)}
    r = C.report(f)
    assert r["total"] == 150 and r["books"]["lineages"]["updates"] == 110 and r["books"]["lineages"]["runs"] == 1
    with pytest.raises(C.Wrong):
        C.report({"combine_x": dict(process="q", process_updates=40, updates=41)})


def test_missing_is_not_zero():
    r = C.report({"prepare_old": dict(target_steps=5), "headroom_x": dict(loss=[1]), "prepare_none": dict(target_steps=0, total_updates=0)})
    assert r["runs"]["headroom_x"]["total"] is None and r["books"]["checks and headroom"]["no_count"] == ["headroom_x"]
    assert r["runs"]["prepare_none"]["total"] == 0 and r["books"]["preparing first editors"]["training_only"] == ["prepare_old"]


PAIR = dict(process="b", process_updates=28774400, updates=28774400, updates_before_interruption=55660544)


def test_the_published_comparison_is_charged_with_both_tries():
    """R000014/F43"""
    r = C.report({"combine_wide_young": PAIR})
    assert r["total"] == 84434944
    snapshot = dict(process="a", process_updates=48779264, updates=48779264)                  # an older copy of the same job is not added again once its process is known by name
    later = dict(process="b", process_updates=28774400, replaced={"a": 55660544})
    assert C.report({"combine_wide_young": later, "combine_wide_young_copy": snapshot})["total"] == 84434944


def test_records_carry_every_process_that_wrote_them(tmp_path, monkeypatch):
    from swm2.fleet import engine as F, records as RD
    monkeypatch.setattr(RD, "RUNS", str(tmp_path))
    for name, made in (("p1", 5), ("p2", 7), ("p3", 2)):                                     # interrupted twice; every process saves several times
        monkeypatch.setattr(RD, "PROCESS", name)
        monkeypatch.setattr(RD, "BEFORE", {})
        for x in range(1, made + 1):
            monkeypatch.setattr(F, "MADE", [x])
            RD.save("combine_x", dict(loss={}))
    d = RD.load("combine_x")
    assert d["replaced"] == {"p1": 5, "p2": 7} and d["process"] == "p3" and C.report({"combine_x": d})["total"] == 14
    monkeypatch.setattr(RD, "PROCESS", "p4")                                                  # after the old record that knew only a sum
    monkeypatch.setattr(RD, "BEFORE", {})
    import json
    json.dump(PAIR, open(tmp_path / "combine_y.json", "w"))
    RD.save("combine_y", dict(loss={}))
    assert C.report({"combine_y": RD.load("combine_y")})["total"] == 84434944 + 2


def test_an_audit_that_repeats_the_count_of_a_look_is_not_a_second_look():
    look, audit = dict(updates=183500800), dict(updates=183500800, digests={})
    assert C.report({"confirm_r2": look, "audit_records_r2": audit, "verdict_confirm_r2": audit})["total"] == 183500800
    assert C.report({"confirm_r2": look, "audit_weights_r2": dict(process="p", process_updates=35651584)})["total"] == 183500800 + 35651584      # that one trained networks


def test_a_look_that_died_keeps_what_its_log_calls_finished():
    """R000023/F68: after two of three conditions at least 110,592,000 updates; the third is unknown."""
    sets = {"home": [[l, t] for l in (1, 2, 3) for t in (32, 64)], "changed": [[l, t] for l in (4, 5) for t in (128, 160, 192)], "other": [[l, t] for l in (1, 2) for t in (96, 160, 256)]}
    x = C.lost("waiting\nhome judged\nchanged judged\nTraceback", sets)
    assert x["at least"] == 110592000 and x["at most"] == 196608000 and x["unknown"] == ["other"]
    assert C.lost("home judged\nchanged judged\nother judged\nstored; next", sets) is None and C.lost("", sets)["at least"] == 0
    whole = C.lost("home judged\nchanged judged\nother judged", sets)["at least"]
    assert whole + whole // 8 + whole // 4 == 270336000                                      # look, dress rehearsal and replay


def test_two_runs_in_one_process_share_its_counter():
    a = dict(total_updates=100, made=100, target_steps=60, process="p", process_updates=100)
    b = dict(total_updates=100, made=200, target_steps=60, process="p", process_updates=200)
    r = C.report({"prepare_x": a, "prepare_y": b})
    assert r["total"] == 200
    for bad in (dict(b, made=90), dict(b, made=300), dict(total_updates=100, made=200, target_steps=60)):
        with pytest.raises(C.Wrong):
            C.report({"prepare_x": a, "prepare_y": bad})

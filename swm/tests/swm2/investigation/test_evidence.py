"""EXECUTION_PRIORITIES 10: copies of the records are damaged in the ways that must not pass. Runs on invented records; ``AGENTRS_REAL_RECORDS=1`` runs the same damage on copies of the real ones."""
import copy
import json
import os
import shutil

import numpy as np
import pytest

from swm2.investigation import evidence as V

REC, EDITOR, FULL = "recursion: evolved editor with its memory beats frozen ancestor without", "recursion: evolved editor beats frozen ancestor at equal memory", "research loop: constructed algorithms beat the best fixed rule on unseen targets"


def invent(d, gain=0.03, seed=0, better=("live", "live_nomem")):
    """Records of a campaign in which the evolved editor is better by ``gain``."""
    r = np.random.default_rng(seed)
    n = lambda m, k=8: (m + r.normal(0, 0.002, k)).round(5).tolist()
    for l in V.LINEAGES:
        rows, before = [], f"i0-{l}"
        for g in V.GENS:
            row = {}
            for a in V.REC_ARMS:
                v = 0.8 * (1 - (gain * g if a in better and g > 1 else 0.0))
                row[a] = {"rules": {"unseen": n(v)}, "models": {"tables": n(v), "mech": n(v)}, "digest": f"{l}-{g}-{a}", "recipient": before, "edit": {"identity": a == "none", "steps": 96 if a != "none" else 0, "rules": f"{a}{g}"}}
            row["renamed0"] = copy.deepcopy(row["frozen0"])
            if g == 1:
                row["live"] = copy.deepcopy(row["frozen0"])
            before = row["live"]["digest"]
            rows.append(row)
        json.dump({"lineage": l, "cfg": {"M": 96}, "evaluator": f"e1:{l}", "I0": {"digest": f"i0-{l}"}, "R0": {"rules": [{"unseen": n(0.9)}], "models": [{"tables": n(0.9), "mech": n(0.9)}]}, "gens": rows}, open(d / f"recursion_{l}.json", "w"))
    for s in V.SEEDS:
        for a, v in {"full": 0.7, "blind": 0.75, "notrial": 0.7, "chance": 0.7}.items():
            json.dump({"arm": a, "seed": s, "evaluator": f"e2:{s}", "curve": {"0": {"unseen": n(0.9)}, "960": {"unseen": n(v)}}}, open(d / f"researcher_{a}_{s}.json", "w"))
        json.dump({"seed": s, "evaluator": f"e2:{s}", "scores": {k: {"unseen": n(0.76)} for k in V.OPPONENTS}}, open(d / f"researcher_opponents_{s}.json", "w"))
    for s in V.INV_SEEDS:
        for a, v in {"full": -1.0, "random": -0.3, "nofailure": -0.4, "targetonly": -1.0, "shuffled": -0.3, "screen": -0.6}.items():
            json.dump({"arm": a, "seed": s, "trained": {k: {"log_ratio": [n(v)] * 6, "counts": {"evaluated": 3000}, "problems": f"{k}{s}", "budget": 8} for k in ("newpairs", "deeper")}}, open(d / f"inventor_{a}_{s}.json", "w"))


@pytest.fixture
def runs(tmp_path):
    if os.environ.get("AGENTRS_REAL_RECORDS"):
        for f in os.listdir(V.RUNS):
            if f.startswith(("recursion_", "researcher_", "inventor_")):
                shutil.copy(os.path.join(V.RUNS, f), tmp_path / f)
    else:
        invent(tmp_path)
    return tmp_path


def change(runs, f, name="recursion_2"):
    d = json.load(open(runs / f"{name}.json"))
    f(d)
    json.dump(d, open(runs / f"{name}.json", "w"))
    return V.status(str(runs))


def test_untouched_records_are_valid(runs):
    s = V.status(str(runs))
    assert all(v["execution"] == "VALID" for v in s.values()), s
    if not os.environ.get("AGENTRS_REAL_RECORDS"):
        assert s[REC]["result"] == "SUPPORTED" and s["research loop: separate trials pay for themselves"]["result"] == "UNSUPPORTED"


def test_deleting_autonomous_results_while_keeping_controls(runs):
    s = change(runs, lambda d: [g.pop("live") for g in d["gens"]])
    assert s[REC]["execution"] == "NOT_TESTED" and s[REC]["result"] is None


def test_memory_alone_earns_the_editor_nothing(tmp_path):
    invent(tmp_path, better=("live", "frozen0_mem"))
    s = V.status(str(tmp_path))
    assert s[REC]["result"] == "SUPPORTED" and s[EDITOR]["execution"] == "VALID" and s[EDITOR]["result"] != "SUPPORTED"


def test_editor_credit_needs_other_actions(runs):
    if not os.environ.get("AGENTRS_REAL_RECORDS"):
        assert V.status(str(runs))[EDITOR]["result"] == "SUPPORTED"
    s = change(runs, lambda d: d["gens"][1]["live_nomem"]["edit"].update(rules=d["gens"][1]["frozen0"]["edit"]["rules"]))
    assert s[EDITOR]["execution"] == "CONTAMINATED"


def test_a_changed_model_score_of_the_renamed_editor(runs):
    s = change(runs, lambda d: d["gens"][1]["renamed0"]["models"]["mech"].__setitem__(0, 0.123))
    assert s[REC]["execution"] == s[EDITOR]["execution"] == "CONTAMINATED"


def test_deleting_the_frozen_ancestor(runs):
    assert change(runs, lambda d: d["gens"][2].pop("frozen0"))[REC]["execution"] == "NOT_TESTED"


def test_invention_claims_can_be_broken(runs):
    k, t = "invention: failure information is needed", "invention: seeing where the program fails helps"
    if not os.environ.get("AGENTRS_REAL_RECORDS"):
        s = V.status(str(runs))
        assert s[k]["result"] == "SUPPORTED" and s[t]["result"] == "UNSUPPORTED"
    assert change(runs, lambda d: [x["counts"].update(evaluated=30 * x["counts"]["evaluated"]) for x in d["trained"].values()], "inventor_full_2")[k]["execution"] == "CONTAMINATED"        # a larger search budget
    assert change(runs, lambda d: d["trained"]["deeper"].update(problems="other"), "inventor_nofailure_3")[k]["execution"] == "CONTAMINATED"
    assert change(runs, lambda d: d["trained"].pop("deeper"), "inventor_full_1")[k]["execution"] == "NOT_TESTED"
    os.remove(runs / "inventor_nofailure_1.json")
    assert V.status(str(runs))[k]["execution"] == "NOT_TESTED"


def test_deleting_a_whole_lineage_or_generation(runs):
    assert change(runs, lambda d: d["gens"].pop())[REC]["execution"] == "NOT_TESTED"
    os.remove(runs / "recursion_4.json")
    assert V.status(str(runs))[REC]["execution"] == "NOT_TESTED"


def test_another_evaluator(runs):
    assert change(runs, lambda d: d.update(evaluator="other:" + d["evaluator"].split(":")[1]))[REC]["execution"] == "CONTAMINATED"
    assert change(runs, lambda d: d.update(evaluator="e1:0" if d["lineage"] else "e1:1"))[REC]["execution"] == "CONTAMINATED"      # judged on the targets of another lineage
    assert change(runs, lambda d: d.update(evaluator="other:1"), "researcher_full_1")[FULL]["execution"] == "CONTAMINATED"


def test_researcher_seeds_must_have_targets_of_their_own_and_all_opponents(runs):
    s = change(runs, lambda d: d["scores"].pop("tuned_per_problem"), "researcher_opponents_3")
    assert s[FULL]["execution"] == "NOT_TESTED"
    for a in ("full", "blind"):
        s = change(runs, lambda d: d.update(evaluator=json.load(open(runs / "researcher_full_2.json"))["evaluator"]), f"researcher_{a}_1")
    assert s["research loop: observation is needed"]["execution"] == "CONTAMINATED"


def test_unchanged_parent_in_place_of_the_artifact(runs):
    def f(d):
        c = d["gens"][1]["live"]
        c["digest"] = c["recipient"]
    assert change(runs, f)[REC]["execution"] == "CONTAMINATED"


def test_removed_target_results(runs):
    assert change(runs, lambda d: d["gens"][1]["live"].pop("models"))[REC]["execution"] == "NOT_TESTED"
    assert change(runs, lambda d: d["curve"].clear(), "researcher_full_1")[FULL]["execution"] == "NOT_TESTED"


def test_recipient_swapped_budget_changed_or_name_matters(runs):
    keep = open(runs / "recursion_2.json").read()
    for f in (lambda d: d["gens"][1]["frozen0"].update(recipient="x"), lambda d: d["gens"][1]["live"]["edit"].update(steps=960), lambda d: d["gens"][1]["renamed0"].update(digest="x"),
              lambda d: d.update(lineage=3)):
        assert change(runs, f)[REC]["execution"] == "CONTAMINATED"
        open(runs / "recursion_2.json", "w").write(keep)


def test_valid_null_passes_execution_and_is_not_supported(tmp_path):
    invent(tmp_path, gain=0.0)
    s = V.status(str(tmp_path))[REC]
    assert s["execution"] == "VALID" and s["result"] in ("UNSUPPORTED", "INCONCLUSIVE")


def test_controls_alone_support_nothing(tmp_path):
    invent(tmp_path)
    for l in V.LINEAGES:
        change(tmp_path, lambda d: [[g.pop(a) for a in ("live", "live_nomem")] for g in d["gens"]], f"recursion_{l}")
    s = V.status(str(tmp_path))
    assert s[REC]["result"] is None and s["recursion: descendants improve over generations"]["result"] is None

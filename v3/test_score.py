"""Run with python -B -m unittest -v test_score from this directory.
Generate illustrative, deliberately synthetic records with
python -B test_score.py --fixture acquisition /tmp/demo
or replace acquisition with recursion. Never use fixtures as research evidence.
"""
import argparse
import json
from pathlib import Path
import sys
import unittest

import score


def fixture(mode):
    units = [{"family": f, "task": t, "seed": s, "query": f"Q_{f}_{t}"}
             for f, t in (("A", "X"), ("A", "Y"), ("B", "Z")) for s in (0, 1)]
    plan = dict(run="SYNTHETIC_EXAMPLE", mode=mode, units=units,
                cost_unit="example_compute_units", budget=100, margin=0.01)
    rows = []
    for unit in units:
        token = f'{unit["query"]}_{unit["seed"]}'
        base = dict(unit, run=plan["run"])
        if mode == "acquisition":
            losses = {"active8": .48, "active32": .40, "baseline8": .50, "baseline32": .35,
                      "restart32": .39, "replay32": .45, "fixed32": .39, "noedit32": .41}
            for arm, loss in losses.items():
                start = "prefix8_" if arm in ("active8", "active32", "replay32", "noedit32") else "fresh_"
                rows.append(dict(base, arm=arm, start=start + token, distinct=score.DISTINCT[arm],
                                 loss=loss, cost=25 if arm.endswith("8") else 100))
        else:
            for g in (2, 3):
                losses = {"live": .43 if g == 2 else .39, "frozen": .45,
                          "practised": .44 if g == 2 else .38, "noedit": .50}
                for arm, loss in losses.items():
                    rows.append(dict(base, arm=arm, loss=loss, cost=100, generation=g,
                                     start="target_and_researcher_" + token, memory="empty"))
    return plan, rows


class Tests(unittest.TestCase):
    def test_quality_can_lose_despite_learning(self):
        p, rows = fixture("acquisition")
        r = score.reduce_rows(p, rows)
        d = r["contrasts_positive_is_better"]
        self.assertEqual(r["status"], "DESCRIPTIVE_ONLY")
        self.assertAlmostEqual(d["edge8"], .02)
        self.assertAlmostEqual(d["edge32"], -.05)
        self.assertAlmostEqual(d["extra_progress"], -.07)
        self.assertAlmostEqual(d["information_over_replay"], .05)
        self.assertAlmostEqual(d["vs_restart"], -.01)
        self.assertAlmostEqual(d["vs_refit_fixed"], -.01)
        self.assertAlmostEqual(d["vs_frozen_topology"], .01)
        self.assertEqual(r["families_above_margin"]["edge32"], 0)
        self.assertEqual(r["families_above_margin"]["vs_frozen_topology"], 0)

    def test_family_weighting(self):
        p, rows = fixture("acquisition")
        for row in rows:
            if row["arm"] == "active32" and row["family"] == "B":
                row["loss"] = .20
        self.assertAlmostEqual(score.reduce_rows(p, rows)["mean_loss"]["active32"], .30)

    def test_no_progress_is_valid(self):
        p, rows = fixture("acquisition")
        for row in rows:
            row["loss"] = .7
        self.assertFalse(any(score.reduce_rows(p, rows)["contrasts_positive_is_better"].values()))

    def test_recursion_can_lose_to_practice(self):
        r = score.reduce_rows(*fixture("recursion"))
        d = r["contrasts_positive_is_better"]
        self.assertAlmostEqual(d["growth_live_gain"], .04)
        self.assertAlmostEqual(d["g3_live_vs_practised"], -.01)
        self.assertAlmostEqual(d["growth_live_vs_practised"], -.02)
        self.assertEqual(len(r["by_seed"]), 2)

    def test_missing_duplicate_or_extra(self):
        p, rows = fixture("acquisition")
        for broken in ([], rows[1:], rows + [rows[0]], rows[:-1] + [rows[0]],
                       rows + [dict(rows[0], seed=999)]):
            with self.assertRaises(ValueError):
                score.reduce_rows(p, broken)
        for units in ([], p["units"] * 2):
            with self.assertRaises(ValueError):
                score.reduce_rows(dict(p, units=units), rows)

    def test_tampering(self):
        for mode in ("acquisition", "recursion"):
            p, rows = fixture(mode)
            changes = [dict(cost=101), dict(loss=float("nan")), dict(cost=-1), dict(start="other"),
                       dict(loss=True), dict(seed=True), dict(run="wrong"), dict(query="easier")]
            if mode == "acquisition":
                changes.extend([dict(distinct=32), dict(cost=10, arm="active32")])
            else:
                changes.extend([dict(generation=1), dict(memory="better")])
            for change in changes:
                with self.subTest(mode=mode, change=change), self.assertRaises(ValueError):
                    score.reduce_rows(p, [dict(rows[0], **change)] + rows[1:])

    def test_bad_prefix_and_placebo(self):
        for arm, change in (("active32", dict(cost=24)), ("replay32", dict(distinct=32))):
            p, rows = fixture("acquisition")
            next(r for r in rows if r["arm"] == arm).update(change)
            with self.assertRaises(ValueError):
                score.reduce_rows(p, rows)

    def test_invalid_json(self):
        for raw in ('{"loss":1,"loss":2}', '{"loss":NaN}'):
            with self.assertRaises(ValueError):
                score.parse(raw)


def write_example():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", choices=["acquisition", "recursion"], required=True)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    plan, rows = fixture(args.fixture)
    args.directory.mkdir(parents=True, exist_ok=True)
    with (args.directory / "PLAN.json").open("x") as f:
        print(json.dumps(plan, indent=2), file=f)
    with (args.directory / "ROWS.jsonl").open("x") as f:
        for row in rows:
            print(json.dumps(row), file=f)


if __name__ == "__main__":
    write_example() if "--fixture" in sys.argv else unittest.main()

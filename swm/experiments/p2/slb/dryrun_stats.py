"""Dry run of the v1-v2 comparison pipeline on existing v1 rows ($0; no new episodes).

Builds stand-in ``swm2`` run directories in a temporary root whose rows are copies of v1's equal-budget SWM runs
(``results/slb/slb_b1eq_swm_s*`` / ``slb_b2eq_swm_s*``), with a manifest in the layout ``run_slb_v2.py`` writes
(``method = "swm2"``), and checks that ``slb_stats_v2.compare``:

1. reproduces ``slb_stats`` on v1 alone (same groups, same paired result for swm:notes_consolidated);
2. with the stand-ins as ``swm2``, gives swm2:notes_consolidated == the published v1 swm:notes_consolidated result
   (REPORT §4.1b / §4.2b, 3 + 3 runs) and swm2:swm a point difference of exactly 0;
3. ignores pilots, partial-window runs and fake runs.

Output: ``swm/results/p2_slb/dryrun_stats_check.json`` (labelled: stand-in rows, not a v2 result).
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import slb_stats_v2 as V  # noqa: E402

TRACK = V.TRACK
CASES = {"banking_l1": ("slb_b1eq_", "slb_b1eq_swm_s"), "banking_l2": ("slb_b2eq_", "slb_b2eq_swm_s")}


def make_standins(root: Path, scenario: str, src_prefix: str) -> list[str]:
    made = []
    for src in sorted((TRACK / "results" / "slb").glob(src_prefix + "*")):
        d = root / ("p2_slb_dry_" + src.name)
        d.mkdir(parents=True)
        man = json.loads((src / "manifest.json").read_text())
        man.update(run_id=d.name, method="swm2", condition="DRY RUN stand-in: v1 SWM rows relabelled swm2",
                   pilot=False, fake=False, windows=None)
        (d / "manifest.json").write_text(json.dumps(man, indent=1))
        shutil.copy(src / "summary.json", d / "summary.json")
        shutil.copy(src / "rows.jsonl", d / "rows.jsonl")
        made.append(d.name)
    # runs that must be ignored
    for tag, extra in (("pilot", {"pilot": True}), ("partial", {"windows": [0]}), ("fake", {"fake": {"executor": True}})):
        d = root / f"p2_slb_dry_ignored_{tag}"
        d.mkdir()
        src = TRACK / "results" / "slb" / (src_prefix + "0")
        man = json.loads((src / "manifest.json").read_text())
        man.update(run_id=d.name, method="swm2", **extra)
        (d / "manifest.json").write_text(json.dumps(man, indent=1))
        shutil.copy(src / "summary.json", d / "summary.json")
        (d / "rows.jsonl").write_text((src / "rows.jsonl").read_text().replace('"reward": 1.0', '"reward": 0.0'))
    return made


def main() -> dict:
    out: dict = {"label": "DRY RUN on v1 rows (stand-in swm2 = copies of v1 SWM runs); not a v2 result", "checks": {}}
    ok_all = True
    for scen, (only, src_prefix) in CASES.items():
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "p2_slb"
            root.mkdir()
            made = make_standins(root, scen, src_prefix)
            v1_groups = V.S.load_runs(scen, "ds-flash", False, only)
            v1_only = V.compare(scen, "ds-flash", ["swm:notes_consolidated"], only=[only],
                                roots=(TRACK / "results" / "slb",))
            both = V.compare(scen, "ds-flash", ["swm2:notes_consolidated", "swm2:swm", "swm:notes_consolidated"],
                             only=[only, "p2_slb_dry_"], roots=(TRACK / "results" / "slb", root))
            ref = V.S.paired(v1_groups["swm"], v1_groups["notes_consolidated"], "hidden")
            c = {
                "standins": made,
                "same_groups_as_slb_stats": {k: len(v) for k, v in v1_groups.items()} == v1_only["groups"],
                "slb_stats_swm_vs_notes_hidden": ref,
                "wrapper_v1_only_swm_vs_notes_hidden": v1_only["pairs"]["swm:notes_consolidated"]["hidden"],
                "swm2_vs_notes_hidden": both["pairs"]["swm2:notes_consolidated"]["hidden"],
                "swm2_vs_swm_hidden": both["pairs"]["swm2:swm"]["hidden"],
                "swm2_runs": both["groups"].get("swm2"),
                "ignored_runs_excluded": not any("ignored" in r for r in both["runs"]),
            }
            c["pass"] = (c["same_groups_as_slb_stats"]
                         and c["wrapper_v1_only_swm_vs_notes_hidden"] == ref
                         and {k: v for k, v in c["swm2_vs_notes_hidden"].items() if k != "runs_a"}
                         == {k: v for k, v in ref.items() if k != "runs_a"}
                         and c["swm2_vs_swm_hidden"]["diff"] == 0.0 and c["swm2_runs"] == len(made)
                         and c["ignored_runs_excluded"])
            ok_all &= c["pass"]
            out["checks"][scen] = c
    out["pass"] = ok_all
    dest = TRACK / "results" / "p2_slb" / "dryrun_stats_check.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    print(json.dumps({s: {k: c[k] for k in ("pass", "swm2_vs_notes_hidden", "swm2_vs_swm_hidden")}
                      for s, c in out["checks"].items()}, indent=1))
    return out


if __name__ == "__main__":
    main()

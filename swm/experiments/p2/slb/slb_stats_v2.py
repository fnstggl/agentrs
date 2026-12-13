"""Paired SLB comparisons including SWM v2 runs: ``swm/scripts/slb_stats.py`` (imported, not edited) over v1's
``results/slb/`` AND v2's ``results/p2_slb/``.

``slb_stats.load_runs`` reads only ``results/slb``. This wrapper applies the same selection rules to both roots
(same scenario, executor alias, untruncated, status "ok"; rows paired per test task; groups keyed
``<method>@<learner>`` and ``<method>`` for DeepSeek-Flash learners) and additionally drops pilots, partial-window runs
(``windows`` set) and $0 fake runs, then calls ``slb_stats.paired`` / ``between_run_sd`` unchanged. On v1 rows alone
it reproduces ``slb_stats.load_runs`` exactly (checked in ``tests/swm2/slb/test_slb_stats.py``).

Usage (any Python 3.11+):
  python swm/experiments/p2/slb/slb_stats_v2.py --scenario banking_l1 --pairs swm2:swm swm2:notes_consolidated \
      --only slb_b1eq_ p2_slb_b1_ [--phase test|serving] [--out swm/results/p2_slb/stats_banking_l1.json]
"""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

TRACK = Path(__file__).resolve().parents[3]


def load_slb_stats() -> Any:
    spec = importlib.util.spec_from_file_location("slb_stats_v1", TRACK / "scripts" / "slb_stats.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


S = load_slb_stats()
DEFAULT_ROOTS = (TRACK / "results" / "slb", TRACK / "results" / "p2_slb")


def eligible(man: dict[str, Any], summ: dict[str, Any], scenario: str, exec_alias: str) -> bool:
    if man.get("scenario") != scenario or man.get("truncated") or summ.get("status") != "ok":
        return False
    if man.get("pilot") or man.get("fake") or man.get("windows"):
        return False
    return (man.get("exec_model") or "") in (exec_alias, {"ds-flash": "deepseek-flash"}.get(exec_alias, ""))


def load_runs(scenario: str, exec_alias: str, only: list[str] | tuple[str, ...] = (),
              roots: tuple[Path, ...] = DEFAULT_ROOTS, phase: str = "test") -> tuple[dict[str, list], list[str]]:
    """Groups of per-task results, as ``slb_stats.load_runs`` builds them, over several result roots. Returns the
    groups and the run directories used."""
    S.PHASE = phase
    only_t = tuple(only)
    groups: dict[str, list] = defaultdict(list)
    used: list[str] = []
    for root in roots:
        if not Path(root).exists():
            continue
        for d in sorted(Path(root).iterdir()):
            if not d.is_dir() or (only_t and not d.name.startswith(only_t)):
                continue
            mf, sf = d / "manifest.json", d / "summary.json"
            if not (mf.exists() and sf.exists()):
                continue
            man, summ = json.loads(mf.read_text()), json.loads(sf.read_text())
            if not eligible(man, summ, scenario, exec_alias):
                continue
            rf, rz = d / "rows.jsonl", d / "rows.jsonl.gz"
            if not (rf.exists() or rz.exists()):
                continue
            text = rf.read_text() if rf.exists() else gzip.decompress(rz.read_bytes()).decode()
            per_task = S._per_task(text)  # noqa: SLF001 -- the v1 row reader, unchanged
            key = man["method"] + (f"@{man['learn_model']}" if man.get("learn_model") else "")
            groups[key].append(per_task)
            used.append(str(d))
            if man.get("learn_model") in (None, "ds-flash") or not man.get("learn_model"):
                groups.setdefault(man["method"], [])
                if key != man["method"]:
                    groups[man["method"]].append(per_task)
    return dict(groups), used


def compare(scenario: str, exec_alias: str, pairs: list[str], *, only: list[str] = (), phase: str = "test",
            roots: tuple[Path, ...] = DEFAULT_ROOTS) -> dict[str, Any]:
    groups, used = load_runs(scenario, exec_alias, only, roots, phase)
    res: dict[str, Any] = {"scenario": scenario, "exec": exec_alias, "phase": phase, "only": list(only),
                           "roots": [str(r) for r in roots], "runs": used,
                           "groups": {k: len(v) for k, v in groups.items()},
                           "between_run_sd_hidden": {k: S.between_run_sd(v, "hidden") for k, v in groups.items()},
                           "pairs": {}}
    for pr in pairs:
        x, y = pr.split(":")
        if x not in groups or y not in groups:
            res["pairs"][pr] = {"missing": [g for g in (x, y) if g not in groups]}
            continue
        res["pairs"][pr] = {c: S.paired(groups[x], groups[y], c) for c in ("hidden", "fully_specified")}
    return res


def main(argv: list[str] | None = None) -> dict[str, Any]:
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="banking_l1")
    p.add_argument("--exec", default="ds-flash")
    p.add_argument("--pairs", nargs="+", required=True)
    p.add_argument("--only", nargs="*", default=[])
    p.add_argument("--phase", default="test", choices=["test", "serving"])
    p.add_argument("--roots", nargs="*", default=[str(r) for r in DEFAULT_ROOTS])
    p.add_argument("--out", default="")
    a = p.parse_args(argv)
    res = compare(a.scenario, a.exec, a.pairs, only=a.only, phase=a.phase, roots=tuple(Path(r) for r in a.roots))
    txt = json.dumps(res, indent=1)
    print(txt)
    if a.out:
        Path(a.out).write_text(txt)
    return res


if __name__ == "__main__":
    main()

"""Independent re-implementation of the AB development rule, compared with swm2.skills.ab.is_dev on every AB task
name. Only task NAMES are extracted (regex on the raw info text, as ab.dev_rows does); no reserved row is parsed and
nothing but counts is written. Rule (P2_env reservation + amendment 1): development = AB_DEV, plus the
amendment's names removed from AB_HO_APPS; never AB_HO_ID; never the AB_HO_APPS names that remain."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _common import OUT, PILOT, TRACK, task_name_from_file  # noqa: E402

from swm2.skills import ab  # noqa: E402

ENV = TRACK / "archaeology" / "raw" / "P2_env"
r = json.loads((ENV / "ab_reservation.json").read_text())
a = json.loads((ENV / "ab_reservation_amendment_1.json").read_text())
HO_ID, HO_APPS, DEV = set(r["AB_HO_ID"]), set(r["AB_HO_APPS"]), set(r["AB_DEV"])
MOVED = set(a["removed_from_AB_HO_APPS"])


def mine(name: str) -> bool:
    if name in HO_ID:
        return False
    if name in HO_APPS and name not in MOVED:
        return False
    return name in DEV or (name in MOVED and name in HO_APPS)


def main() -> None:
    res = {"counts": {"AB_HO_ID": len(HO_ID), "AB_HO_APPS": len(HO_APPS), "AB_DEV": len(DEV), "moved": len(MOVED),
                      "moved_not_in_HO_APPS": len(MOVED - HO_APPS), "moved_in_HO_ID": len(MOVED & HO_ID),
                      "DEV_and_HO_ID": len(DEV & HO_ID), "DEV_and_HO_APPS": len(DEV & HO_APPS),
                      "HO_ID_and_HO_APPS": len(HO_ID & HO_APPS),
                      "amendment_remaining_claim": a["AB_HO_APPS_remaining"],
                      "HO_APPS_minus_moved": len(HO_APPS - MOVED)}}
    ab._ensure_path()
    from automationbench.domains import DOMAINS
    rx = re.compile(r'"task_name"\s*:\s*"([^"]+)"')
    names = []
    for dom in DOMAINS:
        for row in DOMAINS[dom]():
            raw = row["info"]
            m = rx.search(raw) if isinstance(raw, str) else None
            names.append(m.group(1) if m else None)
    allnames = set(n for n in names if n)
    res["ab_rows"] = len(names)
    res["rows_without_name"] = names.count(None)
    res["distinct_names"] = len(allnames)
    res["names_in_reservation_files"] = len(HO_ID | HO_APPS | DEV)
    res["ab_names_not_in_any_list"] = len(allnames - (HO_ID | HO_APPS | DEV))
    res["listed_names_not_in_ab"] = len((HO_ID | HO_APPS | DEV) - allnames)
    probe = allnames | HO_ID | HO_APPS | DEV | MOVED | {"", "x", "sales.", "AB_DEV"}
    dis = sorted(n for n in probe if mine(n) != ab.is_dev(n))
    res["disagreements_is_dev_vs_independent"] = len(dis)
    res["dev_count_independent"] = sum(mine(n) for n in allnames)
    res["dev_count_is_dev"] = sum(ab.is_dev(n) for n in allnames)
    # enforcement: make()/dev_row()/instruction() refuse reserved names; dev_rows never returns one
    env = ab.ABSkillEnv()
    refused = {"make": 0, "instruction": 0, "dev_row": 0}
    reserved_names = sorted(n for n in allnames if not mine(n))
    for n in reserved_names:
        for fn, key in ((env.make, "make"), (env.instruction, "instruction"), (ab.dev_row, "dev_row")):
            try:
                fn(n)
            except ab.ReservedTaskError:
                refused[key] += 1
    res["reserved_or_unknown_names_tried"] = len(reserved_names)
    res["refused"] = refused
    leaked = 0
    for dom in DOMAINS:
        if dom in ab.DOMAINS_PUBLIC or True:
            try:
                rows = ab.dev_rows(dom)
            except Exception:  # noqa: BLE001
                continue
            leaked += sum(1 for k in rows if not mine(k))
    res["dev_rows_returning_non_dev"] = leaked
    traj = sorted((PILOT / "trajectories").glob("*.json"))
    res["pilot_trajectories"] = len(traj)
    res["pilot_trajectories_non_dev (independent)"] = sum(not mine(task_name_from_file(p)) for p in traj)
    used = ["operations.safety_certification_gap_analysis"]
    smoke = json.loads((TRACK / "archaeology/raw/P2_skills_impl/p2dev_skills_smoke/summary_revalidated.json").read_text())
    blob = json.dumps(smoke)
    l2_refs = sorted(set(re.findall(r'"((?:sales|marketing|operations|support|finance|hr)\.[a-z0-9_]+)"', blob)))
    res["smoke_task_refs_found"] = len(l2_refs)
    res["smoke_task_refs_non_dev"] = [x for x in l2_refs if not mine(x)]
    (OUT / "dev_rule").mkdir(parents=True, exist_ok=True)
    (OUT / "dev_rule" / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

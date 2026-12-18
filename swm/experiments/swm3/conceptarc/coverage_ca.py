"""Zero-call coverage ($0): for each task, run the agent's model-free channels (stage search, object-rule search)
with a given library and report whether a consistent program is found and whether it is right on the test inputs.

    coverage_ca.py --lib <library.json | snapshot.json> [--role DEV] [--halves GA,GB] [--base] [--out f.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "transfer"))
import common  # noqa: E402,F401

import data as D  # noqa: E402
from swm2.cl import ContinualAgent  # noqa: E402


class NoModel:
    def __call__(self, msgs, max_tokens=0):
        raise RuntimeError("no model in a coverage run")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--lib", required=True)
    p.add_argument("--role", default="DEV")
    p.add_argument("--halves", default="GA,GB")
    p.add_argument("--base", action="store_true")
    p.add_argument("--out", default="")
    a = p.parse_args()
    obj = json.loads(Path(a.lib).read_text())
    state = obj if "library" in obj else {"library": obj}
    tids = [t for h in a.halves.split(",") for t in D.ids(a.role, h)]

    def one(tid):
        t = D.load(tid)
        ag = ContinualAgent(NoModel(), state=json.loads(json.dumps(state)), learn=False,
                            cfg={"base": a.base, "use_episodes": False, "use_api": False, "max_calls": 0})
        tests, truths = [x for x, _ in t["test"]], [y for _, y in t["test"]]
        try:
            r = ag.acquire(D.key(tid), t["train"], tests)
        except RuntimeError:
            r = {"path": "none", "preds": []}
        preds = r.get("preds") or [[] for _ in truths]
        any3 = [y in p_[:3] for p_, y in zip(preds, truths)] if r["path"] in ("search", "rule") else [False] * 3
        return {"tid": tid, "half": D.SPLIT["tasks"][tid]["half"], "group": D.SPLIT["tasks"][tid]["group"],
                "path": r["path"], "found": r["path"] in ("search", "rule"), "any3": any3, "rule": r.get("rule"),
                "steps": r.get("steps")}
    with ThreadPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(one, tids))
    lib = state["library"]["entries"]
    summ = {"lib": a.lib, "entries": len(lib), "kinds": {k: sum(e["kind"] == k for e in lib) for k in
                                                          ("stage", "helper", "objects", "predicate", "action")},
            "tasks": len(rows), "found": sum(r["found"] for r in rows),
            "right_all3": sum(r["found"] and all(r["any3"]) for r in rows),
            "right_inputs": sum(sum(r["any3"]) for r in rows),
            "by_half": {h: {"found": sum(r["found"] for r in rows if r["half"] == h),
                            "right_all3": sum(r["found"] and all(r["any3"]) for r in rows if r["half"] == h)}
                        for h in a.halves.split(",")}}
    print(json.dumps(summ))
    for r in rows:
        if r["found"]:
            print("  ", r["tid"], r["half"], r["path"], sum(r["any3"]), r["rule"] or r["steps"])
    if a.out:
        Path(a.out).write_text(json.dumps({"summary": summ, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()

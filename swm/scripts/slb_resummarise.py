"""Recompute the score fields of a ServeLearnBench run's summary.json from its rows files, using the same official
scoring code (servelearnbench.scoring) and the same aggregation as experiments/run_slb.py and run_slb_chain.py.
Costs, status and timings are kept as recorded.

Why this exists: on 2026-12-09 ~03:45 UTC a `git stash` / `git stash pop` replaced rows files that three running
processes held open, so their later rows went to the original (unlinked) inodes. The full files were recovered from
those inodes after the processes exited, but each run had already computed its summary from the stale visible copy.

  PYTHONPATH=swm/src /home/user/swm_ext/venvs/servelearn/bin/python swm/scripts/slb_resummarise.py \
      results/slb/slb_b1_g_rag_s0 results/slb_chain/slb_chain_b1r1_swm_glm_s0 --reason "..."
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

from servelearnbench.scoring import read_rows, setting_scores


def per_window(rows: list[dict]) -> dict:
    by_w: dict[int, list] = {}
    for r in rows:
        if r.get("phase") == "test":
            by_w.setdefault(r["window"], []).append(r)
    return {w: setting_scores(rs) for w, rs in sorted(by_w.items())}


def resum_run(d: Path) -> dict:
    s = json.loads((d / "summary.json").read_text())
    _, rows = read_rows(str(d / "rows.jsonl"))
    serving = [r for r in rows if r.get("phase") == "serving"]
    new = {"overall": setting_scores(rows), "per_window": per_window(rows), "n_serving": len(serving),
           "serving_mean_reward": sum(r["reward"] for r in serving) / max(1, len(serving))}
    old = {k: s.get(k) for k in new}
    s.update(json.loads(json.dumps(new)))
    return s, old


def resum_chain(d: Path) -> dict:
    s = json.loads((d / "summary.json").read_text())
    man = json.loads((d / "manifest.json").read_text())
    old = {"phases": json.loads(json.dumps(s.get("phases"))), "retention": s.get("retention")}
    for tag in list(s.get("phases", {})):
        _, rows = read_rows(str(d / f"{tag}.jsonl"))
        s["phases"][tag].update(json.loads(json.dumps({"overall": setting_scores(rows),
                                                        "per_window": per_window(rows)})))
    first, last_w = man["chain"][0], str(man["retest_window"])
    k1 = f"p1_{first}"
    kr = [k for k in s["phases"] if k.startswith(f"p{len(man['chain']) + 1}_retest_")]
    if k1 in s["phases"] and kr:
        s["retention"] = {"window": int(last_w), "before": s["phases"][k1]["per_window"].get(last_w),
                          "after": s["phases"][kr[0]]["per_window"].get(last_w)}
    return s, old


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--reason", required=True)
    a = ap.parse_args()
    for p in a.dirs:
        d = Path(p)
        s, old = (resum_chain(d) if (d / "manifest.json").exists() and
                  "chain" in json.loads((d / "manifest.json").read_text()) else resum_run(d))
        s.setdefault("rescored", []).append({"at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                                             "reason": a.reason, "before": old})
        (d / "summary.json").write_text(json.dumps(s, indent=1))
        print(d.name, json.dumps(s.get("overall") or {k: v["overall"] for k, v in s["phases"].items()}),
              "retention" in s and json.dumps(s["retention"]) or "")


if __name__ == "__main__":
    main()

"""Import CAM Live LC's per-objective records (branch backup/cam-live, plain git: summary.json + decisions.jsonl)
into CAM Reuse's summaries.jsonl schema, so CAM Live's arms can be compared world by world with CAM Reuse's arms on
the same worlds, objectives, budget and statistics. Read-only on CAM Live's backup.

    python import_lc_records.py --repo /workspace/cam-reuse/repo --out $CAM_REUSE_HOME/experiments/camlive_lc \
        v2xl/p1/L v2xl/p1/NL v2xl/p1/R v2/p1/L v2/p3/E v2/p3/Ef
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def show(repo: str, path: str) -> str:
    return subprocess.run(["git", "-C", repo, "show", f"origin/backup/cam-live:{path}"], capture_output=True,
                          text=True, check=True).stdout


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--repo", default="/workspace/cam-reuse/repo")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for arm in a.arms:
        for w in range(8):
            base = f"experiments/cam_live/lc/{arm}/w{w}"
            try:
                s = json.loads(show(a.repo, base + "/summary.json"))
                dec = [json.loads(l) for l in show(a.repo, base + "/decisions.jsonl").splitlines() if l.strip()]
            except subprocess.CalledProcessError:
                continue
            rows = []
            for o in s["summary"]:
                dd = [d for d in dec if d["obj"] == o["obj"]]
                cg = [float(d["eval"]["chosen_good"]) for d in dd if d.get("eval")]
                mg = [float(d["eval"]["mass_good"]) for d in dd if d.get("eval")]
                rows.append({"lifetime": f"camlive-lc-{arm}-w{w}", "episode": f"o{o['obj']:03d}", "index": o["obj"],
                             "world": w, "feature": o["feature"], "agent": f"camlive-lc/{arm}",
                             "achieved": bool(o["achieved"]), "t_achieved": o["to_goal"],
                             "decisions": o["decisions"], "verified_return": float(o.get("return", 0.0)),
                             "pass_share": float(o.get("share", 0.0)),
                             "mass_good": sum(mg) / len(mg) if mg else float("nan"),
                             "chose_good": sum(cg) / len(cg) if cg else 0.0, "seconds": 0.0,
                             "extra": {"source": f"backup/cam-live:{base}", "code": s.get("code", "")}})
            d = Path(a.out) / arm.replace("/", "_") / f"w{w}"
            d.mkdir(parents=True, exist_ok=True)
            with open(d / "summaries.jsonl", "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
        print("imported", arm, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

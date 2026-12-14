"""Report of R3P runs: python experiments/swm3/synth/report_live.py results/swm3/slb/<run> [<run> ...]
Per stream and window: test Hidden / FS (x100), MIN and mean over streams; decisions by source with their scores;
the knowledge-action gap (program decision chosen by the system but not the final decision); serving Hidden by
block of 12; synthesis rounds, change points and cost. Reads only the row files (no request text)."""
from __future__ import annotations

import collections
import glob
import json
import sys
from pathlib import Path


def pct(xs):
    return round(100 * sum(xs) / len(xs), 1) if xs else None


def load(d: Path):
    test = {}
    for f in sorted(glob.glob(str(d / "rows_shard*.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            if r.get("phase") == "test" and r.get("status") == "ok":
                test[(r["arm"], r["rep"], r["window"], r["ref"])] = r
    serving = collections.defaultdict(list)
    for f in sorted(glob.glob(str(d / "serving_*_r*.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            serving[(r["arm"], r["rep"])].append(r)
    return list(test.values()), serving


def main() -> None:
    out = {}
    for run in sys.argv[1:]:
        d = Path(run)
        test, serving = load(d)
        print(f"\n===== {d.name}")
        keys = sorted({(r["arm"], r["rep"], r["window"]) for r in test})
        per = {}
        for arm, rep, w in keys:
            rs = [r for r in test if (r["arm"], r["rep"], r["window"]) == (arm, rep, w)]
            hid = [r["score"] for r in rs if r["category"] == "hidden"]
            fs = [r["score"] for r in rs if r["category"] != "hidden"]
            per[(arm, rep, w)] = {"hidden": pct(hid), "fs": pct(fs), "n_hidden": len(hid), "n_fs": len(fs)}
            src = collections.defaultdict(list)
            gap = 0
            for r in rs:
                s = r.get("synth") or {}
                src[(s.get("source") or "-", r["category"] == "hidden")].append(r["score"])
                if str(s.get("source", "")).startswith("program") and s.get("final") not in ("executed", "agreed"):
                    gap += 1
            per[(arm, rep, w)]["by_source"] = {f"{k[0]}|{'H' if k[1] else 'FS'}": [len(v), pct(v)] for k, v in sorted(src.items())}
            per[(arm, rep, w)]["ka_gap"] = gap
            per[(arm, rep, w)]["low_conf"] = [sum(1 for r in rs if (r.get("synth") or {}).get("low_conf")),
                                              pct([r["score"] for r in rs if (r.get("synth") or {}).get("low_conf")])]
            per[(arm, rep, w)]["test_cost"] = round(sum(u.get("cost_usd", 0) for r in rs for u in (r.get("usage") or {}).values()), 3)
            print(f"{arm} r{rep} w{w}: Hidden {per[(arm, rep, w)]['hidden']} ({len(hid)})  FS {per[(arm, rep, w)]['fs']} ({len(fs)})  "
                  f"KA gap {gap}  low-conf n/score {per[(arm, rep, w)]['low_conf']}")
            print("    test decisions by source [n, score]:", json.dumps(per[(arm, rep, w)]["by_source"]))
        for arm in sorted({k[0] for k in keys}):
            for w in sorted({k[2] for k in keys}):
                hs = [v["hidden"] for k, v in per.items() if k[0] == arm and k[2] == w and v["hidden"] is not None]
                fs = [v["fs"] for k, v in per.items() if k[0] == arm and k[2] == w and v["fs"] is not None]
                if hs:
                    print(f"{arm} w{w}: Hidden per stream {hs} MIN {min(hs)} mean {round(sum(hs) / len(hs), 1)} | "
                          f"FS {fs} MIN {min(fs) if fs else None} mean {round(sum(fs) / len(fs), 1) if fs else None}")
        for (arm, rep), rows in sorted(serving.items()):
            rows.sort(key=lambda r: (r["window"], r["pos"]))
            blocks = []
            for i in range(0, len(rows), 12):
                b = rows[i:i + 12]
                blocks.append([pct([r["score"] for r in b if r["category"] == "hidden"]),
                               pct([r["score"] for r in b if r["category"] != "hidden"])])
            src = collections.defaultdict(list)
            for r in rows:
                s = r.get("synth") or {}
                src[(s.get("source") or "-") + ("/" + s["why"] if s.get("source") == "model" and s.get("why") else "")].append(r["score"])
            rounds = [(r.get("synth") or {}).get("round") for r in rows]
            rounds = [x for x in rounds if x]
            cost = max([(r.get("synth") or {}).get("cost_usd") or 0 for r in rows] or [0])
            ex = round(sum(u.get("cost_usd", 0) for r in rows for u in (r.get("usage") or {}).values()), 3)
            print(f"serving {arm} r{rep}: n {len(rows)} Hidden {pct([r['score'] for r in rows if r['category'] == 'hidden'])} "
                  f"FS {pct([r['score'] for r in rows if r['category'] != 'hidden'])}")
            print("    Hidden/FS by block of 12:", blocks)
            print("    decisions by source [n, score]:", json.dumps({k: [len(v), pct(v)] for k, v in sorted(src.items())}))
            print(f"    synthesis rounds {len(rounds)} at n={[x['n'] for x in rounds]} alive={[x['alive'] for x in rounds]} "
                  f"model calls kept/repaired: {sum(1 for x in rounds for m in x['members'] if m['stop'] == 'kept')}/"
                  f"{sum(1 for x in rounds for m in x['members'] if m['stop'] != 'kept')} "
                  f"changes {[x['change'] for x in rounds if x.get('change')]} synth cost {round(cost, 3)} USD, other usage {ex} USD")
            per[("serving", arm, rep)] = {"blocks": blocks, "by_source": {k: [len(v), pct(v)] for k, v in src.items()},
                                          "synth_cost": cost, "rounds": len(rounds)}
        out[d.name] = {"|".join(map(str, k)): v for k, v in per.items()}
        (d / "synth_report.json").write_text(json.dumps(out[d.name], indent=1))


if __name__ == "__main__":
    main()

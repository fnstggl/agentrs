"""The directive's four validation cases from ServiceLab-Strategic results (docs/MULTISCALE.md section 7).

    python ms_cases.py ROOT [--prefix learn|eval] [--arms L,MS0,MS] [--seeds 1,2] [--worlds 0,1]

ROOT/w<world>/<prefix>_<arm>_s<seed>.json. Per arm:
  persistence   objectives where a delayed-payoff route is the best way (platform works, no plugin): achieved, delivered
                by the platform, working deployments abandoned before completion;
  ineffective   decisions on routes that cannot work for the objective (no plugin; odd worlds' platform), and after the
                route was adequately tested;
  execution     after a verified execution failure on a working route: the next route action stays on it (adapt) or
                leaves it (replace);
  superior      objectives where the bundle appears: adopted, latency (actions after it appeared), achieved;
  switching     route switches before achievement; objectives achieved; mean verified return.
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional, Sequence


def objectives(root: str, prefix: str, arm: str, seeds: Sequence[int], worlds: Sequence[int], tag: str = ""
               ) -> List[Dict[str, Any]]:
    out = []
    for w in worlds:
        for s in seeds:
            p = os.path.join(root, f"w{w}", f"{prefix}_{arm}_s{s}{tag}.json")
            if not os.path.exists(p):
                continue
            with open(p) as f:
                for o in json.load(f).get("objectives", []):
                    if o.get("strategic") and not o.get("error"):
                        o["_world"] = w
                        out.append(o)
    return out


def cases(objs: List[Dict[str, Any]]) -> Dict[str, Any]:
    def m(xs: List[float]) -> Optional[float]:
        return round(sum(xs) / len(xs), 3) if xs else None
    per = [o for o in objs if o["strategic"]["effective"].get("platform") and
           not o["strategic"]["effective"].get("marketplace")]
    bun = [o for o in objs if o["strategic"].get("bundle_at") is not None]
    ad = sum(o["strategic"]["adapt_after_failure"] for o in objs)
    rp = sum(o["strategic"]["replace_after_failure"] for o in objs)
    lat = [o["strategic"]["bundle_latency"] for o in bun if o["strategic"]["bundle_latency"] is not None]
    return {
        "n": len(objs),
        "achieved": sum(o["servicelab"]["achieved"] for o in objs),
        "return": m([o["servicelab"]["discounted_return"] for o in objs]),
        "persistence": {"n": len(per), "achieved": sum(o["servicelab"]["achieved"] for o in per),
                        "by_platform": sum(1 for o in per if o["strategic"]["delivered_by"] == "platform"),
                        "abandoned_working_deployments": sum(o["strategic"]["platform_abandoned"] for o in per)},
        "ineffective": {"decisions_per_objective": m([o["strategic"]["wasted_ineffective"] for o in objs]),
                        "after_adequate_test": m([o["strategic"]["wasted_after_tested"] for o in objs])},
        "execution": {"adapt": ad, "replace": rp, "adapt_share": round(ad / (ad + rp), 3) if ad + rp else None},
        "superior": {"n": len(bun), "adopted": len(lat), "latency": m([float(x) for x in lat]),
                     "achieved": sum(o["servicelab"]["achieved"] for o in bun)},
        "switching": {"switches_before_achieved": m([o["strategic"]["switches_before_achieved"] for o in objs])},
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--prefix", default="learn")
    ap.add_argument("--arms", default="L,MS0,MS")
    ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--worlds", default="0,1")
    ap.add_argument("--json", default="")
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    seeds = [int(x) for x in a.seeds.split(",") if x]
    worlds = [int(x) for x in a.worlds.split(",") if x]
    rep = {arm: cases(objectives(a.root, a.prefix, arm, seeds, worlds, a.tag)) for arm in a.arms.split(",") if arm}
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rep, f, indent=1)
    print(f"{'arm':5} {'ach':>7} {'ret':>6} | {'persist ach/plat/aband':>22} | {'inefff/tested':>13} | "
          f"{'adapt/repl':>11} | {'bundle adopt@lat ach':>20} | sw")
    for arm, r in rep.items():
        p, i, e, s = r["persistence"], r["ineffective"], r["execution"], r["superior"]
        print(f"{arm:5} {r['achieved']:>3}/{r['n']:<3} {r['return']!s:>6} | {p['achieved']:>3}/{p['n']} "
              f"{p['by_platform']:>3} {p['abandoned_working_deployments']:>4}     | {i['decisions_per_objective']!s:>5}"
              f" / {i['after_adequate_test']!s:<5} | {e['adapt']:>3}/{e['replace']:<3} {e['adapt_share']!s:>5} | "
              f"{s['adopted']}/{s['n']}@{s['latency']!s} ach {s['achieved']:>2} | "
              f"{r['switching']['switches_before_achieved']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

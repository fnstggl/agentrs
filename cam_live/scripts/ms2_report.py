"""Generation-2 report (docs/MULTISCALE2.md) over ServiceLab-Strategic / ServiceLab-Causal runs of
``ms_accept.sh``: per arm, achievement, verified return, information use, commitment measures, decision kinds,
authority and the information gate; paired comparisons (same world, seed and objective index) against a reference.

    python ms2_report.py ROOT --arms L,MS0,MS2u,MS2 [--tag _procr] [--worlds 0,1] [--seeds 1,2] [--ref L]
                         [--roots name=DIR,...] [--json OUT]

ROOT/w<world>/learn_<arm>_s<seed><tag>.json; ``--roots`` lets an arm come from another root (e.g. section 9's runs).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

sys.path.insert(0, os.path.dirname(__file__))
from ms_commit import measures as commit_measures  # noqa: E402
from ms_report import mean, paired  # noqa: E402

INFO = ("servicelab.inspect", "status.check", "forum.search", "wait")


def is_info(op: str) -> bool:
    return op in INFO or op.startswith("internal.")


def obj_rows(res: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for i, o in enumerate(res.get("objectives", [])):
        if o.get("error"):
            continue
        sl = o.get("servicelab") or {}
        st = o.get("strategic") or {}
        lc = (o.get("lcl") or {}).get("decisions") or []
        ms = (o.get("ms") or {}).get("decisions") or []
        n_ach = sl.get("decisions_to_achieve")
        ops = [str(r.get("op", "")) for r in lc]
        upto = ops[: int(n_ach)] if n_ach else ops
        info = [x for x in upto if is_info(x)]
        cm = commit_measures(o) or {}
        kinds: Dict[str, int] = {}
        for d in ms:
            kinds[str(d.get("kind"))] = kinds.get(str(d.get("kind")), 0) + 1
        auth = [d.get("authority") for d in ms if d.get("authority") is not None]
        out.append({"i": i, "feature": o.get("feature"), "achieved": bool(sl.get("achieved")),
                    "ret": float(sl.get("discounted_return") or 0.0), "n": len(upto),
                    "info_share": len(info) / max(1, len(upto)), "forum": sum(1 for x in info if x == "forum.search"),
                    "status": sum(1 for x in info if x == "status.check"),
                    "inspect": sum(1 for x in info if x == "servicelab.inspect"),
                    "internal": sum(1 for x in info if x.startswith("internal.") or x == "wait"),
                    "first_write": cm.get("first_write"), "max_run": cm.get("max_run"),
                    "write_switch": cm.get("write_switch"), "delivered_by": st.get("delivered_by"),
                    "wasted": st.get("wasted_ineffective"), "switches": st.get("switches",
                                                                               st.get("switches_before_achieved")),
                    "token": st.get("token_configured"), "route_set": st.get("route_set"),
                    "max_stage": st.get("max_stage"), "necessary": st.get("info_necessary"),
                    "abandoned": st.get("platform_abandoned"), "tier_refusals": st.get("tier_refusals"),
                    "kinds": kinds, "authority": auth[-1] if auth else None,
                    "eff": st.get("effective") or {}})
    return out


def load(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--arms", default="L,MS0,MS2u,MS2")
    ap.add_argument("--tag", default="")
    ap.add_argument("--prefix", default="learn")
    ap.add_argument("--worlds", default="0,1")
    ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--ref", default="L")
    ap.add_argument("--roots", default="", help="arm=DIR overrides (comma-separated)")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    roots = dict(x.split("=", 1) for x in a.roots.split(",") if "=" in x)
    worlds = [int(x) for x in a.worlds.split(",") if x]
    seeds = [int(x) for x in a.seeds.split(",") if x]
    arms = [x for x in a.arms.split(",") if x]
    data: Dict[str, Dict[tuple, Dict[str, Any]]] = {}
    for arm in arms:
        root = roots.get(arm, a.root)
        for w in worlds:
            for s in seeds:
                res = load(os.path.join(root, f"w{w}", f"{a.prefix}_{arm}_s{s}{a.tag}.json"))
                if res is None:
                    continue
                for r in obj_rows(res):
                    data.setdefault(arm, {})[(w, s, r["i"])] = r
    rep: Dict[str, Any] = {"arms": {}, "paired": {}}
    hdr = (f"{'arm':6} {'obj':>4} {'ach':>7} {'ret':>6} {'info':>5} {'forum':>5} {'1st_w':>5} {'maxrun':>6} "
           f"{'w_sw':>5} {'wasted':>6} {'auth':>5}  kinds")
    print(hdr)
    for arm in arms:
        rows = list(data.get(arm, {}).values())
        if not rows:
            continue
        kinds: Dict[str, int] = {}
        for r in rows:
            for k, v in r["kinds"].items():
                kinds[k] = kinds.get(k, 0) + v
        sm = {"objectives": len(rows), "achieved": sum(r["achieved"] for r in rows),
              "ret": mean([r["ret"] for r in rows]), "info_share": mean([r["info_share"] for r in rows]),
              "forum": mean([r["forum"] for r in rows]), "status": mean([r["status"] for r in rows]),
              "inspect": mean([r["inspect"] for r in rows]), "internal": mean([r["internal"] for r in rows]),
              "first_write": mean([r["first_write"] for r in rows]), "max_run": mean([r["max_run"] for r in rows]),
              "write_switch": mean([r["write_switch"] for r in rows]),
              "wasted": mean([r["wasted"] for r in rows if r["wasted"] is not None]),
              "token": mean([1.0 if r["token"] else 0.0 for r in rows if r["token"] is not None]),
              "route_set": mean([1.0 if r["route_set"] else 0.0 for r in rows if r["route_set"] is not None]),
              "necessary": mean([r["necessary"] for r in rows if r["necessary"] is not None]),
              "max_stage": mean([r["max_stage"] for r in rows if r["max_stage"] is not None]),
              "delivered_by": {k: sum(1 for r in rows if r["delivered_by"] == k)
                               for k in sorted({str(r["delivered_by"]) for r in rows})},
              "kinds_per_obj": {k: round(v / len(rows), 2) for k, v in sorted(kinds.items())},
              "authority_last": rows[-1]["authority"]}
        rep["arms"][arm] = sm
        f = lambda x: "-" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))   # noqa: E731
        print(f"{arm:6} {len(rows):>4} {sm['achieved']:>3}/{len(rows):<3} {f(sm['ret']):>6} {f(sm['info_share']):>5} "
              f"{f(sm['forum']):>5} {f(sm['first_write']):>5} {f(sm['max_run']):>6} {f(sm['write_switch']):>5} "
              f"{f(sm['wasted']):>6} {f(sm['authority_last']):>5}  {sm['kinds_per_obj']}")
    ref = data.get(a.ref, {})
    for arm in arms:
        if arm == a.ref or arm not in data:
            continue
        keys = sorted(set(ref) & set(data[arm]))
        if not keys:
            continue
        p = paired([ref[k]["ret"] for k in keys], [data[arm][k]["ret"] for k in keys])        # arm - ref
        pa = paired([1.0 if ref[k]["achieved"] else 0.0 for k in keys],
                    [1.0 if data[arm][k]["achieved"] else 0.0 for k in keys])
        rep["paired"][f"{arm}-{a.ref}"] = {"return": p, "achieved": pa, "n": len(keys)}
        ci = p.get("ci") or [0.0, 0.0]
        print(f"{arm}-{a.ref}: return {p.get('diff', 0):+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] "
              f"p {p.get('p', float('nan')):.3f} (higher {p.get('higher')}, lower {p.get('lower')}, n {len(keys)}); "
              f"achieved {pa.get('diff', 0):+.3f} (p {pa.get('p', float('nan')):.3f})")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(rep, fh, indent=1, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

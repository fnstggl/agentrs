"""Amendment 3 analysis (revision-gated transfer), count-only: results/swm3/slbx/analysis_gate.json + markdown digest.
Reuses analyze.py's loading and bootstrap (task-level paired percentile bootstrap, 10,000 resamples, seed 20261217)."""
from __future__ import annotations

import json
from pathlib import Path

import analyze as AN

AN.GROUPS.update({"G0": ["G0s1", "G0s2", "G0s3"], "G": ["Gs1", "Gs2", "Gs3"], "Gs1": ["Gs1"], "Gs2": ["Gs2"],
                  "Gs3": ["Gs3"], "T": ["T"], "GT": ["GT"], "Gr": ["Gr"], "G0r": ["G0r"], "Tr": ["Tr"],
                  "Bs": ["Bs1", "Bs2", "Bs3"], "Gb": ["Gs1b", "Gs2b", "Gs3b"], "Grb": ["Grb"]})
OUT = Path(__file__).resolve().parents[3] / "results" / "swm3" / "slbx" / "analysis_gate.json"
RUNS = AN.RUNS


def vals(rows, scen, wins, g):
    return AN.arm_values(rows, scen, wins, g)


def main() -> None:
    rows, _ = AN.load()
    res, md = {}, []
    cls = json.loads((RUNS / "overlap_tasks.json").read_text())
    rcls = json.loads((RUNS / "overlap_tasks_reverse.json").read_text())

    def keys(c, wins):
        return [(v["window"], t) for t, v in cls.items() if v["class"] == c and v["window"] in wins]

    def rkeys(c):
        return [(v["window"], t) for t, v in rcls.items() if v["K_notes"]["class"] == c]

    def line(name, r):
        if r:
            md.append(f"| {name} | {r['n']} | {r['x']:.1f} | {r['y']:.1f} | {r['diff']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}] |")
        return r

    # forward pair
    for label, wins in (("W0", [0]), ("W1", [1]), ("W0+W1", [0, 1])):
        v = {g: vals(rows, "banking_l2", wins, g) for g in ("A", "Bn", "Bs", "G0", "G", "Gs1", "Gs2", "Gs3", "T", "GT", "Gb")}
        out = {"scores": {g: (round(100 * sum(x.values()) / len(x), 2) if x else None) for g, x in v.items()}}
        md.append(f"### forward banking_l1 -> banking_l2, {label}\n\n| arm | score |\n|---|---|")
        for g, s in out["scores"].items():
            if s is not None:
                md.append(f"| {g} | {s} |")
        md.append("\n| contrast / tasks | n | x | y | diff [95% CI] |\n|---|---|---|---|---|")
        for x, y in (("G", "A"), ("G", "Bn"), ("G", "Bs"), ("G0", "A"), ("G0", "Bn"), ("T", "A"), ("GT", "A"),
                     ("GT", "T"), ("G", "T"), ("GT", "Bn"), ("Gb", "A"), ("Gb", "Bn"), ("Gb", "G")):
            for c in ("all", "P+", "P0", "P-"):
                if not (v.get(x) and v.get(y)):
                    continue
                k = None if c == "all" else keys(c, wins)
                if k is not None and not k:
                    continue
                r = AN.boot_diff(v[x], v[y], k)
                if r:
                    out[f"{x}-{y}|{c}"] = r
                    line(f"{x}-{y} | {c}", r)
        res[f"forward {label}"] = out
        md.append("")

    # reverse pair
    wins = [0, 1, 2, 3]
    v = {g: vals(rows, "banking_l1", wins, g) for g in ("A", "Bt", "G0r", "Gr", "Tr", "Grb")}
    out = {"scores": {g: (round(100 * sum(x.values()) / len(x), 2) if x else None) for g, x in v.items()},
           "n": {g: len(x) for g, x in v.items()}}
    md.append("### reverse banking_l2 W0 -> banking_l1 W0-W3\n\n| arm | n | score |\n|---|---|---|")
    for g, s in out["scores"].items():
        if s is not None:
            md.append(f"| {g} | {out['n'][g]} | {s} |")
    md.append("\n| contrast / tasks | n | x | y | diff [95% CI] |\n|---|---|---|---|---|")
    for x, y in (("Gr", "A"), ("Gr", "Bt"), ("G0r", "Bt"), ("Tr", "A"), ("Gr", "Tr"), ("Grb", "A"), ("Grb", "Bt"),
                 ("Grb", "Gr")):
        for c in ("all", "P+", "P0", "P-"):
            if not (v.get(x) and v.get(y)):
                continue
            k = None if c == "all" else rkeys(c)
            r = AN.boot_diff(v[x], v[y], k)
            if r:
                out[f"{x}-{y}|{c}"] = r
                line(f"{x}-{y} | {c}", r)
    for w in wins:
        vw = {g: vals(rows, "banking_l1", [w], g) for g in ("A", "Bt", "Gr", "Tr", "Grb")}
        for x, y in (("Gr", "A"), ("Gr", "Bt"), ("Grb", "A"), ("Grb", "Bt")):
            for c in ("all", "P+", "P-"):
                if vw.get(x) and vw.get(y):
                    k = None if c == "all" else [kk for kk in rkeys(c) if kk[0] == w]
                    if k is not None and not k:
                        continue
                    r = AN.boot_diff(vw[x], vw[y], k)
                    if r:
                        out[f"W{w}:{x}-{y}|{c}"] = r
                        line(f"W{w} {x}-{y} | {c}", r)
    res["reverse W0-W3"] = out

    # rule-status trajectories of the rules behind P+ / P- (by their content)
    def tag(r):
        conds = {c["field"]: c for c in r["when"]}
        cat = conds.get("category", {}).get("value")
        cats = cat if isinstance(cat, list) else [cat]
        if r["kind"] == "txn" and "jewelry" in cats and conds.get("region", {}).get("value") == "overseas" \
                and r["action"] == "deny":
            return "corridor(overseas jewelry deny)"
        if r["kind"] == "txn" and cats == ["electronics"] and r["action"] == "approve":
            ub = [c["value"] for c in r["when"] if c["field"] == "amount" and c["op"] in ("<", "<=")]
            if ub and float(ub[0]) > 500:
                return f"electronics approve up to {ub[0]}" + (
                    f" ({conds['verification']['value']})" if "verification" in conds else "")
        if r["kind"] == "limit" and r["action"] == "approve":
            ub = [c["value"] for c in r["when"] if c["field"] == "amount" and c["op"] in ("<", "<=")]
            if ub and float(ub[0]) > 4200 and float(ub[0]) <= 5000:
                return f"limit approve up to {ub[0]}"
            if ub and float(ub[0]) == 4200:
                return "limit approve up to 4200"
        if r["kind"] == "limit" and r["action"] == "deny" and r.get("reason") == "cap_exceeded":
            lb = [c["value"] for c in r["when"] if c["field"] == "amount" and c["op"] in (">", ">=")]
            if lb and float(lb[0]) <= 4300:
                return f"limit deny cap above {lb[0]}"
        return None

    traj = {}
    for s in ("gS1", "gS2", "gS3", "gT1", "gR", "gS1b", "gS2b", "gS3b", "gRb"):
        d = RUNS / f"gate_{s}"
        if not (d / "history.jsonl").exists():
            continue
        st = json.loads((d / "state.json").read_text())
        tagged = {r["id"]: tag(r) for r in st["rules"] if tag(r)}
        hist = [json.loads(x) for x in (d / "history.jsonl").read_text().splitlines()]
        traj[s] = {f"{rid} {t}": [f"{h['block']}:{h['rules'][rid][0]}/{h['rules'][rid][1]}:{h['rules'][rid][2][:4]}"
                                  for h in hist] for rid, t in tagged.items()}
        traj[s + "_serving_mean_by_window"] = {}
        for h in hist:
            w = h["block"].split("b")[0]
            traj[s + "_serving_mean_by_window"].setdefault(w, []).append(round(h["mean"], 2))
    res["rule_trajectories"] = traj
    md.append("\n### Rule-status trajectories (block: successes/failures in the block: status)\n")
    for s, t in traj.items():
        if s.endswith("_by_window"):
            md.append(f"- {s}: " + "; ".join(f"{w} {sum(m) / len(m):.2f}" for w, m in t.items()))
            continue
        for rid, seq in t.items():
            md.append(f"- {s} {rid}: " + " ".join(seq))
    OUT.write_text(json.dumps(res, indent=1, sort_keys=True))
    print("\n".join(md))


if __name__ == "__main__":
    main()

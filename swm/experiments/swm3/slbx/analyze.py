"""Analysis of p3x_slbx exactly as pre-registered (results/swm3/slbx/PREREG.md). Count-only output:
results/swm3/slbx/analysis.json and a markdown digest on stdout.

Unit: the target task. Arm value on a task = mean over its replicates (Bn = mean over streams bS1-3 x reps).
Paired percentile bootstrap over tasks (10,000 resamples, seed 20261217); class contrasts (H2) resample tasks within
each overlap class independently.
"""
from __future__ import annotations

import collections
import json
import random
from pathlib import Path

RUNS = Path("/home/user/swm_ext/slbx_runs")
OUT = Path(__file__).resolve().parents[3] / "results" / "swm3" / "slbx" / "analysis.json"
B, SEED = 10_000, 20261217
GROUPS = {"A": ["A"], "Bn": ["Bn1", "Bn2", "Bn3"], "Bn1": ["Bn1"], "Bn2": ["Bn2"], "Bn3": ["Bn3"], "Bc": ["Bc1"],
          "C": ["C"], "D": ["D"], "O": ["O"], "Bx": ["Bx1"], "W": ["W"], "Bt": ["Bt"], "Bs": ["Bs1", "Bs2", "Bs3"]}


def load():
    rows = collections.defaultdict(dict)        # (scenario, window, arm) -> {task: [rewards]}
    meta = {}
    cost = collections.Counter()
    for f in sorted((RUNS / "test").glob("*.jsonl")):
        scen, rest = f.stem.split("_w", 1)
        w, arm, rep = rest.split("_")
        for x in f.read_text().splitlines():
            r = json.loads(x)
            rows[(scen, int(w), arm)].setdefault(r["task_id"], []).append(r["reward"])
            meta[(scen, r["task_id"])] = {"slice": r.get("slice"), "family": r.get("family")}
    return rows, meta


def arm_values(rows, scen, windows, group):
    """task -> value (mean over the group's arms' per-arm replicate means); only tasks every arm of the group has."""
    out = {}
    for w in windows:
        per_arm = [rows.get((scen, w, a), {}) for a in GROUPS[group]]
        if not all(per_arm):
            continue
        common = set.intersection(*[set(p) for p in per_arm])
        for t in common:
            out[(w, t)] = sum(sum(p[t]) / len(p[t]) for p in per_arm) / len(per_arm)
    return out


def boot_diff(x: dict, y: dict, keys=None, seed=SEED):
    keys = sorted(set(x) & set(y) if keys is None else set(keys) & set(x) & set(y))
    if not keys:
        return None
    d = [x[k] - y[k] for k in keys]
    rng = random.Random(seed)
    n = len(d)
    bs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return {"n": n, "diff": round(100 * sum(d) / n, 2), "lo": round(100 * bs[int(0.025 * B)], 2),
            "hi": round(100 * bs[int(0.975 * B) - 1], 2),
            "x": round(100 * sum(x[k] for k in keys) / n, 2), "y": round(100 * sum(y[k] for k in keys) / n, 2)}


def boot_contrast(x, y, k1, k2, seed=SEED):
    """(mean x-y on k1) - (mean x-y on k2), stratified bootstrap."""
    k1 = sorted(set(k1) & set(x) & set(y))
    k2 = sorted(set(k2) & set(x) & set(y))
    if not k1 or not k2:
        return None
    d1 = [x[k] - y[k] for k in k1]
    d2 = [x[k] - y[k] for k in k2]
    rng = random.Random(seed)
    bs = []
    for _ in range(B):
        a = sum(d1[rng.randrange(len(d1))] for _ in d1) / len(d1)
        b = sum(d2[rng.randrange(len(d2))] for _ in d2) / len(d2)
        bs.append(a - b)
    bs.sort()
    pt = sum(d1) / len(d1) - sum(d2) / len(d2)
    return {"n1": len(k1), "n2": len(k2), "contrast": round(100 * pt, 2), "lo": round(100 * bs[int(0.025 * B)], 2),
            "hi": round(100 * bs[int(0.975 * B) - 1], 2), "d1": round(100 * sum(d1) / len(d1), 2),
            "d2": round(100 * sum(d2) / len(d2), 2)}


def main() -> None:
    rows, meta = load()
    cls = json.loads((RUNS / "overlap_tasks.json").read_text())
    res = {"arms_present": sorted(f"{s}_w{w}_{a}:{len(v)}tasks,{min(len(x) for x in v.values())}reps"
                                  for (s, w, a), v in rows.items())}
    md = []

    def table(scen, windows, label):
        vals = {g: arm_values(rows, scen, windows, g) for g in GROUPS}
        out = {"scores": {g: round(100 * sum(v.values()) / len(v), 2) if v else None for g, v in vals.items()},
               "n": {g: len(v) for g, v in vals.items()}, "diffs": {}}
        for x, y in [("Bn", "A"), ("Bn1", "A"), ("Bn2", "A"), ("Bn3", "A"), ("Bc", "A"), ("C", "A"), ("Bn", "C"),
                     ("D", "A"), ("O", "A"), ("Bn", "D"), ("Bx", "A"), ("Bn1", "Bx"), ("W", "A"), ("W", "D"), ("Bt", "A"),
                     ("Bs", "A"), ("Bs", "Bn")]:
            r = boot_diff(vals[x], vals[y]) if vals[x] and vals[y] else None
            if r:
                out["diffs"][f"{x}-{y}"] = r
        for cat in ("adapt", "general"):
            keys = [k for k in vals["A"] if meta.get((scen, k[1]), {}).get("slice") == cat]
            for x, y in [("Bn", "A"), ("O", "A"), ("C", "A"), ("D", "A"), ("Bt", "A"), ("Bs", "A")]:
                if vals[x] and vals["A"]:
                    r = boot_diff(vals[x], vals[y], keys)
                    if r:
                        out["diffs"][f"{x}-{y}|{'hidden' if cat == 'adapt' else 'fully_specified'}"] = r
        res[label] = out
        md.append(f"### {label}\n\n| arm | n | score |\n|---|---|---|")
        for g in GROUPS:
            if out["scores"][g] is not None:
                md.append(f"| {g} | {out['n'][g]} | {out['scores'][g]} |")
        md.append("\n| contrast | n | diff [95% CI] |\n|---|---|---|")
        for k, r in out["diffs"].items():
            md.append(f"| {k} | {r['n']} | {r['diff']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}] |")
        md.append("")
        return vals

    v0 = table("banking_l2", [0], "banking_l2 W0")
    v1 = table("banking_l2", [1], "banking_l2 W1")
    v01 = table("banking_l2", [0, 1], "banking_l2 W0+W1")
    table("retail_l1", [0], "retail_l1 W0")
    table("retail_l1", [1], "retail_l1 W1")
    table("retail_l1", [0, 1], "retail_l1 W0+W1")
    table("banking_l1", [3], "banking_l1 W3 (source home check)")
    vrev = table("banking_l1", [0, 1, 2, 3], "banking_l1 W0-W3 (reverse pair, amendment 2)")
    rcls = json.loads((RUNS / "overlap_tasks_reverse.json").read_text()) if (RUNS / "overlap_tasks_reverse.json").exists() else {}
    h6 = {}
    for var in ("K_notes", "K_dev"):
        def rk(c, var=var):
            return [(v["window"], t) for t, v in rcls.items() if v[var]["class"] == c]
        if vrev.get("Bt") and vrev.get("A"):
            h6[var] = {"P+_vs_P0": boot_contrast(vrev["Bt"], vrev["A"], rk("P+"), rk("P0")),
                       "P+": boot_diff(vrev["Bt"], vrev["A"], rk("P+")), "P0": boot_diff(vrev["Bt"], vrev["A"], rk("P0")),
                       "P-": boot_diff(vrev["Bt"], vrev["A"], rk("P-"))}
    res["H6_reverse_overlap_classes"] = h6
    md.append("### H6: Bt - A by overlap class (banking_l1 W0-W3, reverse pair)\n\n| classes | class | n | Bt | A | diff [95% CI] |"
              "\n|---|---|---|---|---|---|")
    for var, d in h6.items():
        for c in ("P+", "P0", "P-"):
            r = d[c]
            if r:
                md.append(f"| {var} | {c} | {r['n']} | {r['x']:.1f} | {r['y']:.1f} | {r['diff']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}] |")
        r = d["P+_vs_P0"]
        if r:
            md.append(f"| {var} | (P+) - (P0) | {r['n1']}/{r['n2']} | | | {r['contrast']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}] |")
    md.append("")

    # H2: overlap classes (banking_l2 W0+W1)
    def keys_of(c, wins=(0, 1)):
        return [(v["window"], t) for t, v in cls.items() if v["class"] == c and v["window"] in wins]
    h2 = {}
    for g in ("Bn", "Bn1", "Bn2", "Bn3", "Bc", "C", "D", "O", "Bx", "W", "Bs"):
        if not v01[g]:
            continue
        h2[g] = {"P+_vs_P0": boot_contrast(v01[g], v01["A"], keys_of("P+"), keys_of("P0")),
                 "P+": boot_diff(v01[g], v01["A"], keys_of("P+")),
                 "P-": boot_diff(v01[g], v01["A"], keys_of("P-")),
                 "P0": boot_diff(v01[g], v01["A"], keys_of("P0")),
                 "P+_by_rule": {r: boot_diff(v01[g], v01["A"], [(v["window"], t) for t, v in cls.items()
                                                                  if v["class"] == "P+" and r in v["rules"]
                                                                  and v["window"] in (0, 1)])
                                for r in ("elec650", "jewelry_corridor")},
                 "P-_by_rule": {r: boot_diff(v01[g], v01["A"], [(v["window"], t) for t, v in cls.items()
                                                                  if v["class"] == "P-" and r in v["rules"]
                                                                  and v["window"] in (0, 1)])
                                for r in ("elec650",)}}
    res["H2_overlap_classes_banking_l2_W0W1"] = h2
    md.append("### H2: Bn - A by overlap class (banking_l2 W0+W1)\n\n| arm | class | n | arm | A | diff [95% CI] |\n"
              "|---|---|---|---|---|---|")
    for g, d in h2.items():
        for c in ("P+", "P0", "P-"):
            r = d[c]
            if r:
                md.append(f"| {g} | {c} | {r['n']} | {r['x']:.1f} | {r['y']:.1f} | {r['diff']:+.1f} "
                          f"[{r['lo']:+.1f}, {r['hi']:+.1f}] |")
        r = d["P+_vs_P0"]
        if r:
            md.append(f"| {g} | (P+) - (P0) | {r['n1']}/{r['n2']} | | | {r['contrast']:+.1f} "
                      f"[{r['lo']:+.1f}, {r['hi']:+.1f}] |")
    # exploratory diagnostics (not pre-registered): case form x overlap class, and procedure use per arm
    from servelearnbench.scenarios import get_bundle
    b2 = get_bundle("banking_l2")
    form = {}
    for w in (0, 1):
        for t in b2["test_set"](w):
            form[(w, t.task_id)] = "batch" if t.z.get("batch") else "ranked" if t.z.get("fallback") else "single"
    diag = {}
    for g in ("Bn", "Bx", "Bc", "C", "D", "O", "W", "Bs"):
        if not v01.get(g):
            continue
        for f in ("single", "ranked", "batch"):
            for c in ("P0",):
                keys = [k for k in keys_of(c) if form.get(k) == f]
                r = boot_diff(v01[g], v01["A"], keys)
                if r:
                    diag[f"{g}-A|{c}|{f}"] = r
    res["diag_form_banking_l2_W0W1"] = diag
    md.append("\n### Exploratory: arm - A on P0 tasks by case form (banking_l2 W0+W1)\n\n| contrast | n | arm | A | diff [95% CI] |\n|---|---|---|---|---|")
    for k, r in diag.items():
        md.append(f"| {k} | {r['n']} | {r['x']:.1f} | {r['y']:.1f} | {r['diff']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}] |")
    proc = collections.defaultdict(collections.Counter)
    for f in sorted((RUNS / "test").glob("banking_l2_w[01]_*.jsonl")):
        arm = f.stem.split("_")[3]
        for x in f.read_text().splitlines():
            r = json.loads(x)
            acts = [ln.strip()[8:].split("(", 1)[0] for ln in r["record"].splitlines() if ln.strip().startswith("action: ")]
            fm = form.get((r["window"], r["task_id"]), "?")
            c = proc[arm]
            c["episodes"] += 1
            c["read_docs_any"] += "read_docs" in acts
            c[f"n_{fm}"] += 1
            c[f"{fm}_reward"] += r["reward"]
            if fm == "ranked":
                c["ranked_used_execute_leg"] += "execute_leg" in acts
            if fm == "batch":
                c["batch_used_decide_batch"] += "decide_batch" in acts
            c["tool_calls"] += r["n_tool"]
            c["usd_tokens_out"] += r["tokens"]["output"]
    res["diag_procedure_banking_l2_W0W1"] = {a: dict(c) for a, c in proc.items()}
    md.append("\n### Exploratory: procedure use per arm (banking_l2 W0+W1, all episodes)\n\n| arm | episodes | read_docs used | "
              "ranked: execute_leg used | batch: decide_batch used | score single / ranked / batch | tool calls / ep |\n|---|---|---|---|---|---|---|")
    for a, c in sorted(proc.items()):
        md.append(f"| {a} | {c['episodes']} | {100 * c['read_docs_any'] / c['episodes']:.0f}% | "
                  f"{100 * c['ranked_used_execute_leg'] / max(1, c['n_ranked']):.0f}% | "
                  f"{100 * c['batch_used_decide_batch'] / max(1, c['n_batch']):.0f}% | "
                  f"{100 * c['single_reward'] / max(1, c['n_single']):.0f} / {100 * c['ranked_reward'] / max(1, c['n_ranked']):.0f} / "
                  f"{100 * c['batch_reward'] / max(1, c['n_batch']):.0f} | {c['tool_calls'] / c['episodes']:.1f} |")
    OUT.write_text(json.dumps(res, indent=1, sort_keys=True))
    print("\n".join(md))


if __name__ == "__main__":
    main()

"""Amendment 5 analysis (form-level transfer, acquisition speed). Count-only: results/swm3/slbx/analysis_forms.json +
markdown digest. Learning curves from the serving streams (same tasks, same order in every arm); paired bootstrap over
serving tasks; blocks-to-criterion (first block b with mean(blocks b..b+2) >= 0.80); test classes P+/P-/R+/P0."""
from __future__ import annotations

import json
import random
from pathlib import Path

import analyze as AN

RUNS = AN.RUNS
OUT = Path(__file__).resolve().parents[3] / "results" / "swm3" / "slbx" / "analysis_forms.json"
CRIT = 0.80
STREAMS = {"A0": ["forms_f0"], "T": ["gate_tT"], "G": ["gate_gS1", "gate_gS2", "gate_gS3"],
           "Gb": ["gate_gS1b", "gate_gS2b", "gate_gS3b"], "GT": ["gate_gT1"],
           "F": ["forms_fS1", "forms_fS2", "forms_fS3"], "FT": ["forms_fT1"]}
AN.GROUPS.update({"G": ["Gs1", "Gs2", "Gs3"], "F": ["Fs1", "Fs2", "Fs3"], "FT": ["FT"], "Gb": ["Gs1b", "Gs2b", "Gs3b"], "T": ["T"],
                  "GT": ["GT"], "Fr": ["Fr"], "Grb": ["Grb"], "Tr": ["Tr"]})


def serving(stream: str) -> list[dict]:
    p = RUNS / stream / "rows.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def curve(rows, w):
    blocks = {}
    for r in rows:
        if r["block"].startswith(f"w{w}b"):
            blocks.setdefault(int(r["block"].split("b")[1]), []).append(r["reward"])
    return [blocks[k] for k in sorted(blocks)]


def btc(blocks) -> int:
    for b in range(len(blocks)):
        pool = [x for blk in blocks[b:b + 3] for x in blk]
        if len(blocks[b:b + 3]) == 3 and sum(pool) / len(pool) >= CRIT:
            return b + 1
    return 10


def boot(d: list, seed=AN.SEED):
    rng = random.Random(seed)
    n = len(d)
    bs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(AN.B))
    return {"n": n, "diff": round(100 * sum(d) / n, 2), "lo": round(100 * bs[int(0.025 * AN.B)], 2),
            "hi": round(100 * bs[int(0.975 * AN.B) - 1], 2)}


def main() -> None:
    res, md = {}, []
    # ---------------- learning curves
    per_task = {}
    md.append("### Serving learning curves, banking_l2 (mean reward per block of 12; arms with several streams "
              "averaged)\n")
    for arm, streams in STREAMS.items():
        rows = [serving(s) for s in streams]
        rows = [r for r in rows if r]
        if not rows:
            continue
        res.setdefault("curves", {})[arm] = {}
        res.setdefault("btc", {})[arm] = {}
        vals = {}
        for rs in rows:
            for r in rs:
                vals.setdefault(r["task_id"], []).append(r["reward"])
        per_task[arm] = {k: sum(v) / len(v) for k, v in vals.items()}
        for w in (0, 1):
            cs = [curve(rs, w) for rs in rows]
            nb = min(len(c) for c in cs)
            if nb == 0:
                continue
            mean_curve = [round(sum(sum(c[b]) / len(c[b]) for c in cs) / len(cs), 2) for b in range(nb)]
            b2c = sorted(btc(c) for c in cs)
            res["curves"][arm][f"W{w}"] = mean_curve
            res["btc"][arm][f"W{w}"] = {"per_stream": b2c, "median": b2c[len(b2c) // 2]}
            md.append(f"- {arm} W{w}: {' '.join(f'{x:.2f}' for x in mean_curve)} | window mean "
                      f"{sum(sum(sum(c[b]) for b in range(len(c))) / sum(len(c[b]) for b in range(len(c))) for c in cs) / len(cs):.3f}"
                      f" | blocks-to-criterion {b2c} (median {b2c[len(b2c) // 2]})")
    md.append("\n### Paired serving accuracy (per serving task, W0+W1 and first 3 blocks of each window)\n\n"
              "| contrast | tasks | n | diff [95% CI] |\n|---|---|---|---|")
    early = set()
    for s in STREAMS["A0"]:
        for r in serving(s):
            if int(r["block"].split("b")[1]) < 3:
                early.add(r["task_id"])
    for x, y in (("F", "T"), ("F", "A0"), ("F", "Gb"), ("FT", "T"), ("T", "A0"), ("Gb", "A0"), ("GT", "T"),
                 ("F", "G")):
        if x not in per_task or y not in per_task:
            continue
        for lab, keys in (("all", None), ("early", early)):
            ks = sorted(set(per_task[x]) & set(per_task[y]) & (keys if keys is not None else set(per_task[x])))
            if not ks:
                continue
            r = boot([per_task[x][k] - per_task[y][k] for k in ks])
            res.setdefault("serving_paired", {})[f"{x}-{y}|{lab}"] = r
            md.append(f"| {x}-{y} | {lab} | {r['n']} | {r['diff']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}] |")

    # ---------------- test classes
    rows, _ = AN.load()
    cf = json.loads((RUNS / "overlap_tasks_forms.json").read_text())

    def keys(c):
        return [(v["window"], t) for t, v in cf.items() if v["class_forms"] == c]
    v = {g: AN.arm_values(rows, "banking_l2", [0, 1], g) for g in ("A", "Bn", "Gb", "G", "T", "GT", "F", "FT")}
    md.append("\n### Test, banking_l2 W0+W1 (classes: P+ 13, P- 9, R+ 5, P0 124)\n\n| arm | n | P+ | P- | R+ | P0 | all |"
              "\n|---|---|---|---|---|---|---|")
    res["test_scores"] = {}
    for g, x in v.items():
        if not x:
            continue
        sc = {c: (round(100 * sum(x[k] for k in keys(c) if k in x) / max(1, sum(1 for k in keys(c) if k in x)), 1))
              for c in ("P+", "P-", "R+", "P0")}
        sc["all"] = round(100 * sum(x.values()) / len(x), 1)
        res["test_scores"][g] = sc
        md.append(f"| {g} | {len(x)} | {sc['P+']} | {sc['P-']} | {sc['R+']} | {sc['P0']} | {sc['all']} |")
    md.append("\n| contrast | class | n | diff [95% CI] |\n|---|---|---|---|")
    for x, y in (("F", "A"), ("F", "Bn"), ("F", "Gb"), ("F", "T"), ("FT", "T"), ("FT", "GT")):
        if not (v[x] and v[y]):
            continue
        for c in ("all", "P+", "P-", "R+", "P-R+", "P0"):
            k = None if c == "all" else (keys("P-") + keys("R+")) if c == "P-R+" else keys(c)
            r = AN.boot_diff(v[x], v[y], k)
            if r:
                res.setdefault("test_paired", {})[f"{x}-{y}|{c}"] = r
                md.append(f"| {x}-{y} | {c} | {r['n']} | {r['diff']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}] |")

    # ---------------- reverse
    rc = json.loads((RUNS / "overlap_tasks_reverse.json").read_text())
    vr = {g: AN.arm_values(rows, "banking_l1", [0, 1, 2, 3], g) for g in ("A", "Bt", "Grb", "Tr", "Fr")}
    if vr["Fr"]:
        md.append("\n### Reverse pair, banking_l1 W0-W3 (K_notes classes)\n\n| contrast | class | n | x | y | diff [95% CI] |"
                  "\n|---|---|---|---|---|---|")
        for x, y in (("Fr", "A"), ("Fr", "Bt"), ("Fr", "Grb"), ("Fr", "Tr")):
            for c in ("all", "P+", "P-", "P0"):
                k = None if c == "all" else [(vv["window"], t) for t, vv in rc.items() if vv["K_notes"]["class"] == c]
                r = AN.boot_diff(vr[x], vr[y], k)
                if r:
                    res.setdefault("reverse", {})[f"{x}-{y}|{c}"] = r
                    md.append(f"| {x}-{y} | {c} | {r['n']} | {r['x']:.1f} | {r['y']:.1f} | {r['diff']:+.1f} "
                              f"[{r['lo']:+.1f}, {r['hi']:+.1f}] |")
        fr = serving("forms_fR")
        if fr:
            md.append("- Fr serving curve: " + " / ".join(
                f"W{w}: " + " ".join(f"{sum(b) / len(b):.2f}" for b in curve(fr, w)) for w in range(4)))

    # ---------------- parameter trajectories (electronics thresholds, corridor sets, cap thresholds)
    md.append("\n### Parameter estimates by block (electronics thresholds; overseas set forms; limit cap)\n")
    for s in ("forms_fS1", "forms_fS2", "forms_fS3", "forms_fT1", "forms_fR"):
        p = RUNS / s / "state.json"
        if not p.exists():
            continue
        st = json.loads(p.read_text())
        hist = [json.loads(x) for x in (RUNS / s / "history.jsonl").read_text().splitlines()]
        for f in st["forms"]:
            sel = {c["field"]: c["value"] for c in f["selector"]}
            tag = None
            if f["type"] == "threshold" and sel.get("category") == "electronics":
                tag = f"electronics threshold ({sel.get('verification', 'any')}, {sel.get('region', 'any')})"
            elif f["type"] == "threshold" and f["kind"] == "limit":
                tag = "limit cap threshold"
            elif f["type"] == "set" and sel.get("region") == "overseas" and f["member"]["action"] == "deny":
                tag = "overseas corridor set"
            if not tag:
                continue
            seq = []
            for h in hist:
                e = h["est"].get(f["id"])
                if e is None:
                    seq.append(f"{h['block']}:-")
                elif "lo" in e:
                    seq.append(f"{h['block']}:{e['lo']}..{e['hi']}")
                else:
                    seq.append(f"{h['block']}:{e.get('in')}")
            res.setdefault("trajectories", {})[f"{s} {f['id']} {tag}"] = seq
            md.append(f"- {s} {f['id']} {tag}: " + " ".join(seq))
    OUT.write_text(json.dumps(res, indent=1, sort_keys=True))
    print("\n".join(md))


if __name__ == "__main__":
    main()

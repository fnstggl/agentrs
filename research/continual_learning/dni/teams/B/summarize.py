"""Tables from runs/test_<TAG>.json: per family x method, mean over seeds of final_avg, avg/worst forgetting,
acquisition, plasticity, late plasticity, anytime. Usage: python summarize.py TAG [TAG2 ...] (merged)."""
import json, sys
import numpy as np

KEYS = [("final", lambda c: c["retention"]["final_avg"]), ("forg", lambda c: c["retention"]["avg_forgetting"]),
        ("worst", lambda c: c["retention"]["worst_forgetting"]), ("acq", lambda c: c["learning"]["acquisition"]),
        ("plast", lambda c: c["learning"]["plasticity"]), ("late", lambda c: c["learning"]["late_plasticity"])]


def load(tags):
    R = {}
    for t in tags:
        for fam, d in json.load(open(f"runs/test_{t}.json"))["results"].items():
            for m, v in d.items():
                R.setdefault(fam, {}).setdefault(m, {}).update(v)
    return R


def table(R, fams=None, methods=None):
    lines = []
    for fam in fams or R:
        if fam not in R:
            continue
        lines.append(f"\n### {fam}\n\n| method | n | final | forgetting | worst forg. | acquisition | plasticity | late plast. | anytime |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for m, runs in R[fam].items():
            if m == "fresh" or (methods and m not in methods):
                continue
            vals = {k: [f(r["card"]) for r in runs.values()] for k, f in KEYS}
            vals["anytime"] = [r["anytime"] for r in runs.values()]
            cell = lambda x: "–" if any(v is None for v in x) else (f"{np.mean(x):.3f}" + (f" ± {np.std(x):.3f}" if len(x) > 1 else ""))  # noqa
            lines.append(f"| {m} | {len(runs)} | " + " | ".join(cell(vals[k]) for k in
                         ["final", "forg", "worst", "acq", "plast", "late", "anytime"]) + " |")
        fr = R[fam].get("fresh", {})
        if fr:
            lines.append(f"| fresh (per task) | {len(fr)} | {np.mean([np.mean(v['per_task']) for v in fr.values()]):.3f} | | | | | | |")
    return "\n".join(lines)


def paired(R, fam, a, b, key="final"):
    f = dict(KEYS)[key] if key != "anytime" else None
    seeds = sorted(set(R[fam][a]) & set(R[fam][b]))
    get = (lambda r: r["anytime"]) if key == "anytime" else (lambda r: f(r["card"]))
    d = [get(R[fam][a][s]) - get(R[fam][b][s]) for s in seeds]
    return float(np.mean(d)), float(np.min(d)), float(np.max(d)), len(d)


if __name__ == "__main__":
    R = load(sys.argv[1:])
    print(table(R))
    print()
    for fam in R:
        for b in ["ft", "ewc", "si", "l2", "er_eqbytes", "er100", "lco_init", "lco_noomega_nopull"]:
            if "lco" in R[fam] and b in R[fam]:
                m, lo, hi, n = paired(R, fam, "lco", b)
                print(f"{fam:10s} lco - {b:20s} final {m:+.3f} [{lo:+.3f}, {hi:+.3f}] n={n}")

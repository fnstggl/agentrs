"""Markdown table of seed-mean group scores for every runs/t2_*.json (Team D)."""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
G = ["d1", "d2", "d3", "late", "h2", "h3", "hmacro", "hlate", "hprim", "h4macro", "perception_acc"]
rows = []
for p in sorted(glob.glob(os.path.join(HERE, "runs", "t2_*.json"))):
    if "_try" in p or "BUGGY" in p or "OLDSEMANTICS" in p or "_s12" in p or "OLDALIGN" in p or "SUPERSEDED" in p:
        continue
    d = json.load(open(p))
    g = d["groups"]
    st = d["per_seed"][str(d["seeds"][0])]["stats"]
    al = [v["align"] for v in d["per_seed"].values() if v.get("align")]
    mods = f"{sum(a['n_modules'] for a in al) / len(al):.1f} ({sum(a['matched_distinct'] for a in al) / len(al):.1f})" \
        if al else "-"
    prog = g.get("heldout_program_recovery", {}).get("mean")
    fg = d["card"]["retention"]["avg_forgetting"] if d.get("card") else None
    rows.append((d["preset"], d["arm"], len(d["seeds"]), [g.get(k, {}).get("mean") for k in G], fg, prog, mods,
                 st.get("total_params"), d["cpu_s"] / len(d["seeds"])))
print("| preset | arm | seeds | " + " | ".join(G) + " | avg forgetting | held-out program recovery | modules (aligned) "
      "| total params | CPU-s/seed |")
print("|" + "---|" * (len(G) + 9))
f = lambda v: "-" if v is None else f"{v:.3f}"     # noqa: E731
for pr, arm, n, vals, fg, prog, mods, tp, cpu in sorted(rows):
    print(f"| {pr} | {arm} | {n} | " + " | ".join(f(v) for v in vals) + f" | {f(fg)} | {f(prog)} | {mods} | {tp} | "
          f"{cpu:.0f} |")

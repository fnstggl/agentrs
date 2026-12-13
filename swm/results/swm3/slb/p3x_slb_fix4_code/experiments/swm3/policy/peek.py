"""Rows of a policy store as a compact table (kind, category when the serving rows are next to it, decision
operation, score, what was advised). For the engineer's own eyes; values are not printed.
    python experiments/swm3/policy/peek.py results/swm3/slb/<name> [tag]"""
import json, sys
from pathlib import Path
out = Path(sys.argv[1]); tag = sys.argv[2] if len(sys.argv) > 2 else "R2P_r1"
d = out / f"policy_{tag}"
rows = [json.loads(l) for l in open(d / "rows.jsonl")]
sv = [json.loads(l) for l in open(out / f"serving_{tag}.jsonl")] if (out / f"serving_{tag}.jsonl").exists() else []
cat = {r["pos"] + 1: r["category"] for r in sv}
for r in rows:
    a = r["advised"] or {}
    kind = next((str(v) for f, v in r["feats"].items() if f.endswith(".kind")), "?")
    print(r["t"], cat.get(r["t"], "?")[:3], kind[:5], r["decision"][:46].ljust(46), r["score"], "|", a.get("state"),
          (a.get("decision") or "")[:42], "EXP" if a.get("explore") else "", "followed" if a.get("decision") == r["decision"] else "")
st = json.loads((d / "state.json").read_text())
print("llm", st.get("llm"), "proposals", [(p["status"], p["decision"]) for p in st.get("proposals", [])], "plausible", st.get("plausible"))
print("explore", st.get("explore"))

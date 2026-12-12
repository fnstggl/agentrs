"""Offline replay ($0): feed saved episode traces of an earlier run to the policy learner in stream order and
print the STRUCTURE of the induced tables (no task or policy text): python replay.py <episodes dir> [--text]"""
import glob, json, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from swm2.policy import PolicyStore, episode_case
from swm2.policy.render import table_text

def main():
    d = sys.argv[1]
    st = PolicyStore(tempfile.mkdtemp())
    for p in sorted(glob.glob(d + "/*.json")):
        tr = json.load(open(p))
        c = episode_case(tr["instruction"], tr["transitions"])
        if c is None:
            continue
        fb = tr["feedback"]
        out = st.observe(c, episode=tr["evidence_id"], ref=tr["ref"], t=tr["t"], scope=tr["scope"],
                         score=fb["score"], full=fb["score"] >= 1.0, instruction=tr["instruction"])
        if out.get("drift"):
            print("DRIFT", out["drift"])
    for scope, kinds in st.tables().items():
        for k, t in kinds.items():
            print("==", scope, k, "n", t["n"], "default", t["default"], "conf", t["confidence"], "conflicts", len(t["conflicts"]))
            print("   decisions", t["decisions"])
            if "--text" in sys.argv:
                print(table_text(t, max_tokens=600))
            else:
                for g in t["rules"]:
                    print("   rule", [(p["f"], p["op"]) for p in g["when"]], "->", g["decision"].split("(")[0], g["support"])
                for g in t["avoid"]:
                    print("   avoid", [(p["f"], p["op"]) for p in g["when"]], g["decision"].split("(")[0], g["n"])
    print("anchor/kind fields", {s: (st.anchor(s), st.kind_fields(s)) for s in st.tables()})
main()

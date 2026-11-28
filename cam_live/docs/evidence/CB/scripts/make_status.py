"""docs/status/CB.json from the evidence files (claims per requirement with evidence)."""
import json, os, subprocess
E = "/workspace/camlive/cam_live/docs/evidence/CB"
def load(name):
    p = os.path.join(E, "results", name)
    return json.load(open(p)) if os.path.exists(p) else None
def rows(r):
    return {f"{o['family']}:{o['problem']}": o for o in (r or {}).get("objectives", []) if "decisions" in o}
def brief(o):
    keys = ("achieved", "verified_value", "decisions", "executable_rate", "identical_repeats", "operator_requests",
            "notes_written", "pages_visited_distinct", "chosen_backbone_fraction")
    return {k: o.get(k) for k in keys}
res = {n: {k: brief(v) for k, v in rows(load(n)).items()} for n in
       ("A.json", "B.json", "Bp.json", "BC.json", "BpC_sustained.json", "sustained.json")}
head = {}
for n in ("A_seed1.json", "B_seed1.json", "Bp_seed1.json"):
    p = os.path.join(E, "results", "head", n)
    if os.path.exists(p):
        head[n] = {k: brief(v) for k, v in rows(json.load(open(p))).items()}
commit = subprocess.run(["git", "-C", "/workspace/camlive", "log", "--format=%h", "-1", "--", "cam_live/src/cam_live/agent.py"],
                        capture_output=True, text=True).stdout.strip()
status = json.load(open(os.path.join(E, "status_claims.json")))
status["results"] = {"round1_939be07_seed0": res, "round2_head_seed1": head}
status["commit"] = commit
json.dump(status, open("/workspace/camlive/cam_live/docs/status/CB.json", "w"), indent=1)
print("written", commit)

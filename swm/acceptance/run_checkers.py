"""Run every checker named in manifest.json and compute status from exit codes only.
Status per (requirement, dimension): PASS (all checkers for that dim exit 0), FAIL (any non-zero),
BLOCKED (exit 77, checker reports an infrastructure blocker or was registered but not run here),
UNVERIFIED (no checker registered, or exit 78: the evidence the checker needs has not been produced yet).
Precedence within a dimension: FAIL > BLOCKED > UNVERIFIED > PASS.
A requirement id present in manifest.lock but absent from manifest.json is a hard error: requirements
cannot be dropped. Nothing here reads prose reports. Usage: python run_checkers.py [--only ID[,ID]]"""
import hashlib, json, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).parent; ROOT = HERE.parent
man = json.loads((HERE / "manifest.json").read_text()); lock = json.loads((HERE / "manifest.lock").read_text())
have = {r["id"] for r in man["requirements"]}
missing = [i for i in lock["ids"] if i not in have]
if missing:
    sys.exit(f"manifest.json dropped locked requirements: {missing}")
only = None
if "--only" in sys.argv: only = set(sys.argv[sys.argv.index("--only") + 1].split(","))
commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
prev = {}
rp = HERE / "results" / "latest.json"
if rp.exists(): prev = {r["id"]: r for r in json.loads(rp.read_text())["requirements"]}
rows = []
for r in man["requirements"]:
    if only and r["id"] not in only and r["id"] in prev: rows.append(prev[r["id"]]); continue
    row = {"id": r["id"], "area": r["area"], "title": r["title"], "status": {}, "runs": []}
    for dim, applies in r["dims"].items():
        if not applies: row["status"][dim] = "N/A"; continue
        cmds = r["checkers"].get(dim, [])
        if not cmds: row["status"][dim] = "UNVERIFIED"; continue
        st = "PASS"
        for c in cmds:
            t = time.time(); p = subprocess.run(c, shell=True, cwd=ROOT, capture_output=True, text=True)
            tail = (p.stdout + p.stderr)[-1500:]
            row["runs"].append({"dim": dim, "cmd": c, "exit": p.returncode, "seconds": round(time.time() - t, 1),
                                "output_sha256": hashlib.sha256((p.stdout + p.stderr).encode()).hexdigest(), "tail": tail})
            if p.returncode == 77: st = "BLOCKED" if st in ("PASS", "UNVERIFIED") else st
            elif p.returncode == 78: st = "UNVERIFIED" if st == "PASS" else st  # evidence not produced yet
            elif p.returncode != 0: st = "FAIL"
        row["status"][dim] = st
    rows.append(row)
out = {"commit": commit, "src_dirty": dirty, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "requirements": rows}
rp.write_text(json.dumps(out, indent=1) + "\n")
w = max(len(r["id"]) for r in rows)
print(f"commit {commit[:9]} dirty={dirty}")
for r in rows:
    s = r["status"]; print(r["id"].ljust(w), " ".join(f"{d[:4]}={s[d]:<10}" for d in ("implemented", "integrated", "functional", "empirical")), r["title"][:70])

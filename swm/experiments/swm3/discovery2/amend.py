"""Amend the freeze when code crashes in the confirmation.   python experiments/swm3/discovery2/amend.py <module> "<reason>"

Allowed only if no finished confirmation record used the module, so nothing that is already known can have shaped the repair and nothing already measured changes its meaning. The draw stays: its worlds are still unseen for the crashed jobs.
The first freeze is kept as FREEZE_1.json, crashed records go to superseded/, the amendment (old and new hash, reason, crashed jobs) is written into the sealed freeze.
"""
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../src"))
from swm2.discovery2 import freeze as F  # noqa: E402
from swm2.discovery2 import rec as R  # noqa: E402


def main(module, reason):
    f, d = R.read_json(F.FREEZE), R.read_json(F.DRAW)
    if f["seal"] != R.digest({k: v for k, v in f.items() if k != "seal"}):
        raise SystemExit("the freeze was changed")
    changed = [m for m, h in f["code"].items() if R.code_hash(m) != h]
    moved = [a for a, h in f["artifacts"].items() if R.file_hash(R.art(a)) != h] + [j for j, h in f["records"].items() if R.file_hash(R.path(j)) != h]
    if changed != [module] or moved:
        raise SystemExit(f"more or something else changed: {changed} {moved[:4]}")
    if subprocess.run(["git", "status", "--porcelain", "--", "src"], capture_output=True, text=True, cwd=os.path.join(R.HERE, "../../.."), check=False).stdout.strip():
        raise SystemExit("commit the code first")
    P = F.plan(d["start"])
    made = {k: R.get(k) for k in P if os.path.exists(R.path(k))}
    used = [k for k, r in made.items() if r["status"] == "complete" and module in r["code"]]
    if used:
        raise SystemExit(f"finished confirmation records depend on it: {used[:6]}; a new draw is needed")
    crashed = {k: r["error"].split("\n")[0][:160] for k, r in made.items() if r["status"] != "complete"}
    n = len(f.get("amendments", [])) + 1
    if n == 1:
        shutil.copy(F.FREEZE, F.FREEZE.replace("FREEZE.json", "FREEZE_1.json"))
    to = os.path.join(R.ROOT, "superseded", f"amendment_{n}")
    os.makedirs(to, exist_ok=True)
    for k in crashed:
        shutil.move(R.path(k), os.path.join(to, k + ".json"))
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=R.HERE, check=False).stdout.strip()
    f.setdefault("amendments", []).append({"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "module": module, "before": f["code"][module], "after": R.code_hash(module), "commit": head, "reason": reason, "crashed without a result": crashed,
                                           "finished confirmation records, none uses the module": sum(r["status"] == "complete" for r in made.values()), "seal before": f["seal"]})
    f["code"][module] = R.code_hash(module)
    f["seal"] = R.digest({k: v for k, v in f.items() if k != "seal"})
    R.write_json(F.FREEZE, f)
    F.contract()
    print(f"amendment {n}: {module}; {len(crashed)} crashed records set aside")


if __name__ == "__main__":
    main(*sys.argv[1:3])

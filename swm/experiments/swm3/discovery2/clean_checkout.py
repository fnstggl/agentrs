"""Reproduction from a clean checkout.   python experiments/swm3/discovery2/clean_checkout.py pack <archive.tar.xz>  |  test <archive.tar.xz> <empty folder>

pack   raw records, checkpoints, freeze, draw and contract in one archive, with a list of hashes inside; packs of 12 MB and more go into a second one next to it (<archive>.packs.tar.xz)
test   1. clones the committed state into the folder: nothing of the working copy comes along
       2. repeats some jobs from nothing (worlds, untrained learner, its measurement) and compares with the archived records
       3. runs the quick tests there
       4. unpacks the archive, checks every hash, runs the audit there and compares verdicts and exit code with those of the working copy
Writes CLEAN_CHECKOUT.md into the results folder of the working copy.
"""
import json
import os
import subprocess
import sys
import tarfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SWM = os.path.abspath(os.path.join(HERE, "../../.."))
RES = "results/swm3/discovery2"
FRESH = ["G.build.train", "G.build.fresh", "G.build.dev", "E4.train.gp_raw", "E4.test.gp_raw", "E8.identity", "A0.prefixes"]
sys.path.insert(0, os.path.join(SWM, "src"))


def pack(out):
    from swm2.discovery2 import rec as R
    root = os.path.join(SWM, RES)
    names = [os.path.join("runs", f) for f in sorted(os.listdir(os.path.join(root, "runs"))) if f.endswith(".json")]
    used = {a for n in names for k in ("reads", "writes") for a in (json.load(open(os.path.join(root, n))).get(k) or {})}
    big = [a for a in sorted(used) if os.path.exists(R.art(a))]
    keep = [a for a in big if os.path.getsize(R.art(a)) < 12e6]                              # large packs are rebuilt by their job
    names += [f for f in ("FREEZE.json", "DRAW.json", "EXPERIMENT_CONTRACT.json", "COMPUTE_LEDGER.jsonl", "MANIFEST.json") if os.path.exists(os.path.join(root, f))]
    base = os.path.dirname(root)                                                             # results/swm3: some checkpoints belong to the first cycle
    names = [os.path.join("discovery2", n) for n in names] + [os.path.relpath(R.art(a), base) for a in keep]
    large = [os.path.relpath(R.art(a), base) for a in big if a not in keep]
    h, tmp = {n: R.file_hash(os.path.join(base, n)) for n in names}, out + ".hashes"
    with open(tmp, "w") as f:
        json.dump({"files": h, "large": {n: R.file_hash(os.path.join(base, n)) for n in large}}, f, indent=0)
    with tarfile.open(out, "w:xz", preset=6) as t:
        t.add(tmp, arcname="discovery2/HASHES.json")
        for n in names:
            t.add(os.path.join(base, n), arcname=n)
    os.remove(tmp)
    with tarfile.open(out + ".packs.tar.xz", "w:xz", preset=1) as t:
        for n in large:
            t.add(os.path.join(base, n), arcname=n)
    print(len(large), "large packs", round(os.path.getsize(out + ".packs.tar.xz") / 1e6, 1), "MB")
    print(len(names), "files", round(os.path.getsize(out) / 1e6, 1), "MB")


def sh(cmd, cwd, env):
    t = time.time()
    p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, check=False)
    return p.returncode, (p.stdout + p.stderr), round(time.time() - t, 1)


def test(archive, folder):
    from swm2.discovery2 import audit as A
    from swm2.discovery2 import rec as R
    if os.path.exists(folder) and os.listdir(folder):
        raise SystemExit("the folder must be empty")
    top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=SWM, capture_output=True, text=True, check=True).stdout.strip()
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=SWM, capture_output=True, text=True, check=True).stdout.strip()
    subprocess.run(["git", "clone", "-q", "--no-hardlinks", top, folder], check=True)
    subprocess.run(["git", "checkout", "-q", head], cwd=folder, check=True)
    swm = os.path.join(folder, os.path.relpath(SWM, top))
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"PYTHONPATH": os.path.join(swm, "src")}
    py, L, root = sys.executable, ["# Clean checkout", "", f"Commit `{head[:12]}` cloned into an empty folder on {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}; same machine, same Python packages.", ""], os.path.join(swm, RES)
    ok = True
    L += ["", "Repeated from nothing, without any archived file:", "", "| Job | Runs | Largest difference to the archived record | Seconds |", "|---|---|---|---|"]
    for n in FRESH:
        c, o, s = sh([py, "experiments/swm3/discovery2/run.py", "one", n], swm, env)
        try:
            d = A.close(R.read_json(os.path.join(root, "runs", R.path(n).rsplit("/", 1)[1]))["result"], R.get(n)["result"])
        except (OSError, KeyError, ValueError) as e:
            d = repr(e)[:80]
        good = c == 0 and not isinstance(d, str) and d <= 1e-4
        ok &= good
        L.append(f"| {n} | {'yes' if c == 0 else 'NO: ' + o[-200:]} | {d} | {s} |")
    c, o, s = sh([py, "-m", "pytest", "-q", "tests/swm2/discovery2/test_claims.py", "tests/swm2/discovery2/test_freeze.py", "tests/swm2/discovery2/test_audit.py"], swm, env)
    L += [f"- quick tests: exit {c}, {o.strip().splitlines()[-1]}"]
    ok &= c == 0
    for x in (archive, archive + ".packs.tar.xz"):
        with tarfile.open(x) as t:
            t.extractall(os.path.dirname(root), filter="data")
    h = json.load(open(os.path.join(root, "HASHES.json")))
    bad = [n for n, v in {**h["files"], **h["large"]}.items() if R.file_hash(os.path.join(os.path.dirname(root), n)) != v]
    L += ["", f"- archive: {len(h['files'])} files, {len(bad)} with another hash; {len(h['large'])} large packs from the second archive"]
    c, o, s = sh([py, "-m", "swm2.discovery2.audit", "--fast", "--json"], swm, env)
    try:
        there, here = json.loads(o), A.run()
        same = {k: v["status"] for k, v in there["claims"].items()} == {k: v["status"] for k, v in here["claims"].items()} and {k: v["status"] for k, v in there["experiments"].items()} == {k: v["status"] for k, v in here["experiments"].items()}
        L += [f"- audit in the clone: exit {c} (working copy: {here['exit']}); verdicts of all {len(there['claims'])} conclusions and states of all {len(there['experiments'])} experiments {'identical' if same else 'DIFFERENT'}"]
        ok &= same and c == here["exit"] and not bad
    except ValueError:
        L += [f"- audit in the clone failed: {o[-300:]}"]
        ok = False
    for m, f in (("second", "SECOND.json"), ("encounters", "ENCOUNTERS.json"), ("bridge", "BRIDGE.json"), ("crowd", "CROWD.json"), ("arrangements", "ARRANGEMENTS.json")):
        os.remove(os.path.join(root, f))                                                     # so that an old file cannot pass for a new one
        c, o, s = sh([py, "-m", "swm2.discovery2." + m], swm, env)
        there = R.read_json(os.path.join(root, f)) if os.path.exists(os.path.join(root, f)) else None
        good = there == R.read_json(os.path.join(SWM, RES, f))
        L += [f"- {f}, computed again from the archived records: {'identical' if good else 'DIFFERENT ' + o[-200:]}"]
        ok &= good
    L += ["", f"Result: {'passed' if ok else 'NOT passed'}."]
    open(os.path.join(SWM, RES, "CLEAN_CHECKOUT.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"pack": pack, "test": test}[sys.argv[1]](*sys.argv[2:])

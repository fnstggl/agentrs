"""Reproduction from a clean checkout.   python experiments/swm3/discovery2/clean_checkout.py pack <archive.tar.xz>  |  test <archive.tar.xz> <empty folder>

pack   raw records, checkpoints, freeze, draw and contract in one archive, with a list of hashes inside
test   1. clones the committed state into the folder: nothing of the working copy comes along
       2. runs the quick tests there
       3. repeats some jobs from nothing (worlds, untrained learner, its measurement) and compares with the archived records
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
FRESH = ["G.build.fresh", "G.build.dev", "E4.train.gp_raw", "E4.test.gp_raw", "E8.identity", "A0.prefixes"]
sys.path.insert(0, os.path.join(SWM, "src"))


def pack(out):
    from swm2.discovery2 import rec as R
    root = os.path.join(SWM, RES)
    names = [os.path.join("runs", f) for f in sorted(os.listdir(os.path.join(root, "runs"))) if f.endswith(".json")]
    used = {a for n in names for k in ("reads", "writes") for a in (json.load(open(os.path.join(root, n))).get(k) or {})}
    big = [a for a in sorted(used) if os.path.exists(R.art(a))]
    names += [os.path.join("artifacts", a) for a in big if a[0] not in "he" or not a.endswith(".pkl") or os.path.getsize(R.art(a)) < 30e6]                 # very large packs are rebuilt by their job
    names += [f for f in ("FREEZE.json", "DRAW.json", "EXPERIMENT_CONTRACT.json", "COMPUTE_LEDGER.jsonl", "MANIFEST.json") if os.path.exists(os.path.join(root, f))]
    h = {n: R.file_hash(os.path.join(root, n)) for n in names}
    with open(os.path.join(root, "HASHES.json"), "w") as f:
        json.dump({"files": h, "left out (rebuilt by their job)": [a for a in big if os.path.join("artifacts", a) not in h]}, f, indent=0)
    with tarfile.open(out, "w:xz", preset=6) as t:
        for n in ["HASHES.json", *names]:
            t.add(os.path.join(root, n), arcname=n)
    os.remove(os.path.join(root, "HASHES.json"))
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
    c, o, s = sh([py, "-m", "pytest", "-q", "tests/swm2/discovery2/test_claims.py", "tests/swm2/discovery2/test_freeze.py", "tests/swm2/discovery2/test_audit.py"], swm, env)
    L += [f"- quick tests: exit {c}, {o.strip().splitlines()[-1]}"]
    L += ["", "Repeated from nothing, without any archived file:", "", "| Job | Runs | Largest difference to the archived record | Seconds |", "|---|---|---|---|"]
    ok = c == 0
    for n in FRESH:
        c, o, s = sh([py, "experiments/swm3/discovery2/run.py", "one", n], swm, env)
        try:
            d = A.close(R.read_json(os.path.join(root, "runs", R.path(n).rsplit("/", 1)[1]))["result"], R.get(n)["result"])
        except (OSError, KeyError, ValueError) as e:
            d = repr(e)[:80]
        good = c == 0 and isinstance(d, float) and d <= 1e-4
        ok &= good
        L.append(f"| {n} | {'yes' if c == 0 else 'NO: ' + o[-200:]} | {d} | {s} |")
    with tarfile.open(archive) as t:
        t.extractall(root, filter="data")
    h = json.load(open(os.path.join(root, "HASHES.json")))
    bad = [n for n, v in h["files"].items() if R.file_hash(os.path.join(root, n)) != v]
    L += ["", f"- archive: {len(h['files'])} files, {len(bad)} with another hash; {len(h['left out (rebuilt by their job)'])} large packs left out"]
    c, o, s = sh([py, "-m", "swm2.discovery2.audit", "--fast", "--json"], swm, env)
    try:
        there, here = json.loads(o), A.run()
        same = {k: v["status"] for k, v in there["claims"].items()} == {k: v["status"] for k, v in here["claims"].items()} and {k: v["status"] for k, v in there["experiments"].items()} == {k: v["status"] for k, v in here["experiments"].items()}
        L += [f"- audit in the clone: exit {c} (working copy: {here['exit']}); verdicts of all {len(there['claims'])} conclusions and states of all {len(there['experiments'])} experiments {'identical' if same else 'DIFFERENT'}"]
        ok &= same and c == here["exit"] and not bad
    except ValueError:
        L += [f"- audit in the clone failed: {o[-300:]}"]
        ok = False
    L += ["", f"Result: {'passed' if ok else 'NOT passed'}."]
    open(os.path.join(SWM, RES, "CLEAN_CHECKOUT.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"pack": pack, "test": test}[sys.argv[1]](*sys.argv[2:])

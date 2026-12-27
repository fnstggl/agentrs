"""Private transfer archive of everything git does not hold: records, checkpoints, logs, data, pinned third-party checkouts. Never put its output into git.

    python experiments/swm3/handoff/pack.py OUT_DIR [--scratch DIR]

Writes OUT_DIR/agentrs_v2_private.tar.gz, MANIFEST.json (path, bytes, sha256, where it belongs) inside and next to it, and SHA256SUMS."""
import argparse
import glob
import hashlib
import io
import json
import os
import re
import subprocess
import sysconfig
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
SWM = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
REPO = os.path.dirname(SWM)
INV = "swm/results/swm3/investigation"
DATA = os.environ.get("AGENTRS_DATA", os.path.expanduser("~/.cache/agentrs_v2"))
UP = os.environ.get("AGENTRS_UPSTREAM", "/home/user")
SECRET = re.compile(rb"(gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|sk-[A-Za-z0-9_-]{24,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|hf_[A-Za-z0-9]{30,}|x-access-token:[^@\s]+@)")


def tree(top, to, skip=()):
    for d, ds, fs in os.walk(top):
        ds[:] = sorted(x for x in ds if x != "__pycache__" and os.path.join(d, x) not in skip)
        for f in sorted(fs):
            p = os.path.join(d, f)
            if os.path.isfile(p) and not os.path.islink(p) and not f.endswith((".pyc", ".tmp")) and not f.startswith("._"):
                yield p, os.path.join(to, os.path.relpath(p, top))


def sources(scratch):
    from_repo = lambda sub: tree(os.path.join(REPO, INV, sub), f"repo/{INV}/{sub}")
    yield from from_repo("runs")
    yield from from_repo("artifacts")
    yield from tree(DATA, "data/agentrs_v2")
    for f in sorted(glob.glob("/usr/share/common-licenses/*")):
        if not os.path.islink(f):
            yield f, "data/text/licenses/" + os.path.basename(f)
    for f in sorted(glob.glob(os.path.join(sysconfig.get_paths()["stdlib"], "*.py")))[:60]:
        yield f, "data/text/python_stdlib/" + os.path.basename(f)
    if scratch:
        for f in sorted(os.listdir(scratch)):
            p = os.path.join(scratch, f)
            if os.path.isfile(p):
                yield p, "scratch/" + f
        for f in ("pyds/pydataset-0.2.0.tar.gz",):
            if os.path.exists(os.path.join(scratch, f)):
                yield os.path.join(scratch, f), "data/" + os.path.basename(f)
        v = os.path.join(scratch, "verifier")
        if os.path.isdir(v):
            yield from tree(v, "scratch/verifier", skip=(os.path.join(v, "snap"),))          # its snapshot of the source is commit e2a5bcc16
    for slug in ("sapientinc/hrm-text", "microsoft/ticl", "mbzuai-oryx/loopedwsp", "zgcagi/recurloop", "rssalessio/icpe", "facebookresearch/jepa"):
        yield from tree(os.path.join(UP, slug), "upstream/" + slug)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("out")
    a.add_argument("--scratch")
    a = a.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if subprocess.run(["git", "-C", a.out, "rev-parse"], capture_output=True).returncode == 0 and subprocess.run(["git", "-C", a.out, "check-ignore", "-q", os.path.join(a.out, "x")]).returncode:
        raise SystemExit("the output directory is not ignored by git")
    files, seen = [], set()
    out = os.path.join(a.out, "agentrs_v2_private.tar.gz")
    with tarfile.open(out, "w:gz", compresslevel=6) as t:
        for p, to in sources(a.scratch):
            if to in seen:
                raise SystemExit("twice: " + to)
            seen.add(to)
            b = open(p, "rb").read()
            hit = None if to.startswith(("upstream/", "data/")) else SECRET.search(b)
            if hit or os.path.basename(to) in (".env", "credentials.json", ".netrc", "id_rsa", "id_ed25519", ".git-credentials"):
                raise SystemExit(f"looks like a secret, not packed: {to}")
            if to.startswith("upstream/") and to.endswith(".git/config") and re.search(rb"(extraheader|://[^/\s]*@)", b):
                raise SystemExit(f"credentials in {to}")
            i = tarfile.TarInfo(to)
            i.size, i.mtime, i.mode = len(b), int(os.path.getmtime(p)), 0o755 if os.access(p, os.X_OK) else 0o644
            t.addfile(i, io.BytesIO(b))
            files.append({"path": to, "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()})
        head = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        groups = {}
        for f in files:
            g = groups.setdefault("scratch" if f["path"].startswith("scratch/") else "repo/" + f["path"].split("/")[5] if f["path"].startswith("repo/") else "/".join(f["path"].split("/")[:2]), {"files": 0, "bytes": 0})
            g["files"] += 1
            g["bytes"] += f["bytes"]
        m = json.dumps({"packed_at_commit": head, "restore": {f"repo/{INV}/": f"<checkout>/{INV}/", "data/agentrs_v2/": "$AGENTRS_DATA (default ~/.cache/agentrs_v2)", "upstream/": "$AGENTRS_UPSTREAM (default /home/user)", "data/text/licenses/": "/usr/share/common-licenses/ (only if it differs)",
                        "data/text/python_stdlib/": "for comparison with the standard library of the new Python", "scratch/": "reference only"}, "groups": groups, "files": files}, indent=1).encode()
        i = tarfile.TarInfo("MANIFEST.json")
        i.size = len(m)
        t.addfile(i, io.BytesIO(m))
    open(os.path.join(a.out, "MANIFEST.json"), "wb").write(m)
    h = hashlib.sha256()
    with open(out, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    open(os.path.join(a.out, "SHA256SUMS"), "w").write(f"{h.hexdigest()}  agentrs_v2_private.tar.gz\n{hashlib.sha256(m).hexdigest()}  MANIFEST.json\n")
    print(json.dumps(groups, indent=1), len(files), "files", os.path.getsize(out), "bytes", h.hexdigest())


if __name__ == "__main__":
    main()

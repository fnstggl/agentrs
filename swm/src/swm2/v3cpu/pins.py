"""The pins of the owner's contract, kept outside v3/, and the check that the launcher and the reader both make (v3/CONTRACT.md, "Persistence with a real check").

``preflight`` compares every tracked file of v3/ with the pinned revision of git, independent of the local copy, and then runs the local guard. It returns a receipt that goes into every record; the
reader refuses records without a valid one, so a launcher whose check was cut produces nothing that can carry a claim. This notices drift. It cannot stop somebody who rewrites both programs."""
import hashlib
import json
import os
import subprocess

REV = "7be91ded8faa070829967f34deea04cdd273cc73"
DIGEST = "b5bc32016ba450da13cde7dbeae70da40f490240ac2e1b4bf5b1c45f70181be7"
ROLE = "cpu"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
OWN = ("swm/src/swm2/v3cpu", "swm/experiments/swm3/v3cpu")


class Blocked(RuntimeError):
    pass


def _run(*a, root):
    r = subprocess.run(a, cwd=root, capture_output=True, text=True)
    if r.returncode:
        raise Blocked(f"contract check failed: {' '.join(a[:4])} ... {(r.stdout + r.stderr).strip()[-300:]}")
    return r.stdout.strip()


def code(root=ROOT):
    """Digest of the v3 programs as they are on disk"""
    h = hashlib.sha256()
    for d in OWN:
        for f in sorted(os.listdir(os.path.join(root, d))):
            if f.endswith(".py"):
                h.update((f + " ").encode() + open(os.path.join(root, d, f), "rb").read())
    return h.hexdigest()[:16]


def seal(r):
    return hashlib.sha256(json.dumps({k: r[k] for k in ("rev", "digest", "role", "head", "code")}, sort_keys=True).encode()).hexdigest()[:16]


def preflight(root=ROOT, suite=False):
    """-> receipt; raises ``Blocked``. ``suite``: also the contract's own tests (at installation and before claims)"""
    if not _run("git", "ls-files", "--", "v3", root=root):
        raise Blocked("v3/ is not tracked in this checkout")
    _run("git", "diff", "--exit-code", "--no-ext-diff", "--no-textconv", REV, "--", "v3", root=root)
    _run("python3", "-I", "-B", "v3/guard.py", "check", ROLE, DIGEST, root=root)
    if suite:
        _run("python3", "-B", "-m", "unittest", "discover", root=os.path.join(root, "v3"))
    r = {"rev": REV, "digest": DIGEST, "role": ROLE, "head": _run("git", "rev-parse", "HEAD", root=root), "code": code(root)}
    return dict(r, seal=seal(r))


def valid(r):
    """Is this the receipt of a check against the owner's pins?"""
    return isinstance(r, dict) and all(r.get(k) == v for k, v in (("rev", REV), ("digest", DIGEST), ("role", ROLE))) and bool(r.get("head")) and bool(r.get("code")) and r.get("seal") == seal(r)

"""The owner's pins and the check that runs before every v3 campaign and every reading of v3 results (v3/CONTRACT.md). It notices drift; it does not authenticate anything."""
import os
import subprocess
import sys

REV = "7be91ded8faa070829967f34deea04cdd273cc73"
DIGEST = "b5bc32016ba450da13cde7dbeae70da40f490240ac2e1b4bf5b1c45f70181be7"
ROLE = "gpu"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4))


def check(root=ROOT, suite=False):
    """Raises CalledProcessError when a contract file, a header, the branch or the role is not what the owner pinned."""
    run = lambda *a, cwd=root: subprocess.run(a, cwd=cwd, check=True, stdout=subprocess.DEVNULL)
    if not subprocess.run(["git", "ls-files", "--", "v3"], cwd=root, check=True, capture_output=True, text=True).stdout.strip():
        raise subprocess.CalledProcessError(1, "v3 is not staged or committed")
    run("git", "diff", "--exit-code", "--no-ext-diff", "--no-textconv", REV, "--", "v3")
    run(sys.executable, "-I", "-B", "v3/guard.py", "check", ROLE, DIGEST)
    if suite:
        run(sys.executable, "-B", "-m", "unittest", "discover", cwd=os.path.join(root, "v3"))
    return dict(contract=REV, digest=DIGEST, role=ROLE)

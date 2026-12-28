"""Owner-pinned local research brief. This does not control the shell or authenticate a run."""
from pathlib import Path
import argparse
import hashlib
import subprocess
import sys

BASE = Path(__file__).resolve().parent
BRANCH = {"cpu": "claude/great-ptolemy-vzat1v", "gpu": "claude/agentrs-rsi-v2"}
FILES = ("CONTRACT.md", "challenge.py", "fork.py", "guard.py", "intervene.py", "score.py",
         "test_challenge.py", "test_fork.py", "test_guard.py", "test_intervene.py", "test_score.py")
START = "<!-- AgentRS v3.1 owner priority -->"


def digest(base=BASE):
    # File names and content hashes are both covered. The expected pin is external.
    extra = {f.name for f in base.iterdir()} - set(FILES) - {"__pycache__"}
    if extra:
        raise ValueError("Remove unexpected files from v3 before verification: " + str(sorted(extra)))
    lines = []
    for name in FILES:
        path = base / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing or linked contract component " + name)
        lines.append(name + " " + hashlib.sha256(path.read_bytes()).hexdigest() + "\n")
    return hashlib.sha256("".join(lines).encode("ascii")).hexdigest()


def header(role, pin):
    goal = {"cpu": "Reproduce the persistent 8-to-32 fork, isolate the missing computation, then challenge the GPU path independently.",
            "gpu": "Use one paid, feedback-conditioned architecture-generating episode for training, deployment and recursive evaluation."}
    return f"""{START}
# Current research instructions for {role.upper()} on {BRANCH[role]}

For new AgentRS work the owner's v3.1 research priorities supersede older conflicting research priorities, including old precedence language below. Preserve existing permissions, constraints, preregistrations, freezes and evidence. Follow current user instructions.
{goal[role]}
Read v3/CONTRACT.md and coordination/V3_{role.upper()}.md on startup, resume and after compaction. If that sidecar is absent, begin the first paired experiment. Before new v3 campaigns and reports run from repo root
`python3 -I -B v3/guard.py check {role} {pin}`
If the package is missing, recover the owner's verified copy. Keep existing registered work separate. Never infer progress from check success. Resume the last unresolved scientific decision. A failed experiment is valid evidence. A detached demo is insufficient.
<!-- End AgentRS v3.1 owner priority -->

"""


def confirm(role, pin, install=False, base=BASE):
    if digest(base) != pin:
        raise ValueError("Contract mismatch. Do not regenerate the owner's pin.")
    root = base.parent
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()
    if root != Path(git("rev-parse", "--show-toplevel")).resolve() or base.name != "v3":
        raise ValueError("Install at the root of the intended worktree")
    if git("branch", "--show-current") != BRANCH[role]:
        raise ValueError("Wrong role, branch or detached checkout")
    block = header(role, pin).encode()
    updates = []
    for name in ("AGENTS.md", "CLAUDE.md"):
        f = root / name
        if f.is_symlink() or not f.is_file():
            raise ValueError("Check the existing instruction file " + name)
        orig = f.read_bytes()
        if orig.startswith(block) and orig.count(START.encode()) == 1:
            continue
        if START.encode() in orig or not install:
            raise ValueError("Missing, edited or conflicting owner header in " + name)
        updates.append((f, orig))
    for f, orig in updates:
        if f.read_bytes() != orig:
            raise ValueError("Concurrent edit in " + f.name)
        f.write_bytes(block + orig)
    return root / "coordination" / ("V3_" + role.upper() + ".md")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("install", "check"))
    p.add_argument("role", choices=BRANCH)
    p.add_argument("owner_pin")
    args = p.parse_args()
    try:
        note = confirm(args.role, args.owner_pin, args.command == "install")
        print("PIN_AND_HEADERS_ONLY", args.role, args.owner_pin)
        print("Read v3/CONTRACT.md.", "Resume " + note.name if note.is_file()
              else "No checkpoint yet. Start the shared evidence fork.")
        return 0
    except (ValueError, OSError, subprocess.CalledProcessError) as e:
        print("BLOCKED:", str(e), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

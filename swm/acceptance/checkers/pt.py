#!/usr/bin/env python3
"""Acceptance checker: run existing pytest targets and turn the outcome into an exit code.

    python acceptance/checkers/pt.py [--min-pass N] [--vm] [-k EXPR] <test path or node id> ...

Exit 0   pytest exit 0 AND at least --min-pass (default 1) tests passed AND no test was skipped
         (unless --allow-skips, for files that mix host and VM-only tests).
Exit 1   any failure / error, or fewer passes than required.
Exit 77  BLOCKED: nothing could run here -- the interpreter with the benchmark packages is missing, or every
         collected test was skipped (VM-only / venv-only tests on this host), or --vm was given and the VM run
         is not enabled (SWM_ACCEPT_VM=1 enables it; the Colima VM is shared with live experiments, so the
         default is to register the checker and not run it).

No paid call can result: SWM_COST_LEDGER points at a throwaway file and provider keys are removed from the
environment of the child. Results are cached per (tree digest of src+tests+experiments, arguments) under
$TMPDIR so that one acceptance pass does not run the same target twice; SWM_ACCEPT_NOCACHE=1 disables it.
"""
from __future__ import annotations
import hashlib, json, os, re, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # swm/
MAIN = Path(os.environ.get("SWM_MAIN_CHECKOUT", "/Users/beckettzahedi/Projects/agentrs"))


def python() -> str | None:
    for c in (os.environ.get("SWM_PY"), ROOT / "ext/AutomationBench/.venv/bin/python",
              MAIN / "swm/ext/AutomationBench/.venv/bin/python"):
        if c and Path(c).exists():
            return str(c)
    return None


def tree_digest() -> str:
    g = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout
    paths = ["src", "tests", "experiments"]
    return hashlib.sha256((g("rev-parse", *[f"HEAD:swm/{p}" for p in paths])
                           + g("status", "--porcelain", "--", *paths)
                           + g("diff", "--", *paths)).encode()).hexdigest()


def main() -> int:
    args = sys.argv[1:]
    min_pass, vm, allow_skips, passthru = 1, False, False, []
    while args:
        a = args.pop(0)
        if a == "--min-pass": min_pass = int(args.pop(0))
        elif a == "--vm": vm = True
        elif a == "--allow-skips": allow_skips = True
        else: passthru.append(a)
    if not passthru:
        print("pt.py: no test target"); return 1
    if vm and os.environ.get("SWM_ACCEPT_VM") != "1":
        print("BLOCKED (registered, not run): needs the Linux VM (scripts/vm/run.sh); set SWM_ACCEPT_VM=1 to run. "
              f"targets: {' '.join(passthru)}")
        return 77
    key = hashlib.sha256(json.dumps([tree_digest(), min_pass, vm, allow_skips, passthru]).encode()).hexdigest()[:24]
    cache = Path(tempfile.gettempdir()) / "swm_accept_cache" / f"{key}.json"
    if cache.exists() and os.environ.get("SWM_ACCEPT_NOCACHE") != "1":
        c = json.loads(cache.read_text()); print(c["out"] + "\n(cached result of an identical tree and target)")
        return c["rc"]
    env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
    env.update(PYTHONPATH="src", SWM_COST_LEDGER=str(Path(tempfile.gettempdir()) / "swm_accept_ledger.jsonl"))
    env.setdefault("SWM_AB_ROOT", str(MAIN / "swm/ext/AutomationBench"))
    if vm:
        base = ["scripts/vm/run.sh", "python", "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider"]
    else:
        py = python()
        if not py:
            print("BLOCKED: no interpreter with the benchmark packages (set SWM_PY)"); return 77
        base = [py, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider"]
    # one pytest process per test directory: the directories' conftest / helper module names clash when combined
    opts = [a for a in passthru if a.startswith("-")]; groups: dict[str, list[str]] = {}
    i, plain = 0, []
    while i < len(passthru):
        if passthru[i] == "-k": i += 2; continue
        if not passthru[i].startswith("-"): plain.append(passthru[i])
        i += 1
    kexpr = ["-k", passthru[passthru.index("-k") + 1]] if "-k" in passthru else []
    for t in plain:
        f = t.split("::")[0]; d = f if (ROOT / f).is_dir() else str(Path(f).parent)
        groups.setdefault(d, []).append(t)
    passed = skipped = failed = errors = 0; worst = 0; text = ""; lasts = []
    for d, ts in groups.items():
        p = subprocess.run([*base, *kexpr, *ts], cwd=ROOT, env=env, capture_output=True, text=True)
        out = p.stdout + p.stderr; text += out + "\n"
        last = [l for l in out.strip().splitlines() if l.strip()][-1] if out.strip() else ""
        lasts.append(f"{d}: {last}")
        n = lambda w: int(m.group(1)) if (m := re.search(rf"(\d+) {w}", last)) else 0
        passed += n("passed"); skipped += n("skipped"); failed += n("failed"); errors += n("error")
        if p.returncode not in (0, 5): worst = p.returncode
    last = " || ".join(lasts)
    class _P: returncode = worst
    p = _P()
    if p.returncode not in (0, 5) or failed or errors:
        rc, why = 1, "FAIL"
    elif passed == 0:
        rc, why = 77, "BLOCKED: no test ran on this host (all skipped or none collected)"
    elif passed < min_pass:
        rc, why = 1, f"FAIL: {passed} passed < required {min_pass}"
    elif skipped and not allow_skips:
        rc, why = 77, f"BLOCKED: {skipped} test(s) of this target were skipped on this host (partial run: {passed} passed)"
    else:
        rc, why = 0, "PASS"
    notes = sorted({l.strip()[:200] for l in text.splitlines() if l.startswith(("SKIPPED", "FAILED", "ERROR"))})
    out = f"{why} | pytest exit {p.returncode} | {last} | {' '.join(passthru)}\n" + "\n".join(notes[:12])
    print(out)
    cache.parent.mkdir(parents=True, exist_ok=True); cache.write_text(json.dumps({"rc": rc, "out": out}))
    return rc


if __name__ == "__main__":
    sys.exit(main())

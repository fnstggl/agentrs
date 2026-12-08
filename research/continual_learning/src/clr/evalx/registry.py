"""Append-only experiment registry and manifest validation (PROTOCOL §4, DIRECTIVE Part 5 §32).

`experiments/REGISTRY.jsonl` is shared and append-only: one JSON line per event
  {exp_id, version, event: registered|started|completed|failed|deviation, time, git_commit, git_dirty, code_digest,
   manifest_sha256, prev_sha256, actor, note, ...}.
Appends take an exclusive flock; `prev_sha256` chains each line to the sha256 of the previous line, so truncation,
reordering or in-place edits are detectable (`verify_chain`). Lines appended by hand without the chain are reported,
not rejected.

The manifest (`experiments/<EXP_ID>/manifest.json`) is immutable after registration: its canonical sha256 is
recorded with the "registered" event and the runner refuses to run a manifest whose sha differs from the last
registered / deviation event. Changing it requires an explicit `deviation` event (reason + new sha).
Status lives in the registry, not in the manifest.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
from typing import Optional

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_ROOT = os.path.dirname(os.path.dirname(HERE))
RESEARCH_ROOT = os.path.dirname(SRC_ROOT)
DEFAULT_REGISTRY = os.path.join(RESEARCH_ROOT, "experiments", "REGISTRY.jsonl")
EVENTS = ("registered", "started", "completed", "failed", "deviation")
STATUSES = ("registered", "running", "completed", "failed", "abandoned")

# DIRECTIVE Part 5 §32 fields -> required type
REQUIRED = {
    "exp_id": str, "version": int, "question": str, "hypothesis": str, "refutation": str, "git_commit": str,
    "architecture": dict, "environment": dict, "seeds": dict, "budget": dict, "dependencies": dict,
    "train_command": str, "eval_command": str, "expected_outputs": list, "status": str, "deviations": list,
}
EXP_ID_RE = re.compile(r"^[A-Z0-9][A-Z0-9._-]{1,63}$")


def canonical_sha(manifest: dict) -> str:
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode()).hexdigest()


def validate_manifest(m: dict, runnable: bool = False) -> list[str]:
    """Errors (empty list = valid). runnable=True additionally requires the `cells` section of clr.evalx.runner."""
    err = []
    for k, t in REQUIRED.items():
        if k not in m:
            err.append(f"missing field {k!r}")
        elif not isinstance(m[k], t) or (t is str and not m[k].strip()):
            err.append(f"field {k!r} must be a non-empty {t.__name__}")
    if isinstance(m.get("exp_id"), str) and not EXP_ID_RE.match(m["exp_id"]):
        err.append("exp_id must match " + EXP_ID_RE.pattern)
    if isinstance(m.get("git_commit"), str) and not re.fullmatch(r"[0-9a-f]{7,40}", m["git_commit"]):
        err.append("git_commit must be a hex sha")
    if m.get("status") not in STATUSES:
        err.append(f"status must be one of {STATUSES}")
    seeds = m.get("seeds", {})
    if isinstance(seeds, dict):
        dev = seeds.get("dev", [])
        if not isinstance(dev, list) or not all(isinstance(s, int) and 0 <= s < 2 ** 31 for s in dev):
            err.append("seeds.dev must be a list of ints in [0, 2^31) (public seeds)")
        sealed = seeds.get("sealed", 0)
        if not isinstance(sealed, int) or sealed < 0:
            err.append("seeds.sealed must be a non-negative int (number of sealed seeds drawn by the evaluator)")
        if not dev and not sealed:
            err.append("no seeds")
    if isinstance(m.get("expected_outputs"), list) and not m["expected_outputs"]:
        err.append("expected_outputs is empty")
    if runnable:
        cells = m.get("cells")
        if not isinstance(cells, list) or not cells:
            err.append("runnable manifest needs a non-empty `cells` list")
        else:
            names = set()
            for j, c in enumerate(cells):
                for k in ("config", "episode", "learner"):
                    if k not in c:
                        err.append(f"cells[{j}] missing {k!r}")
                if c.get("config") in names:
                    err.append(f"duplicate cell config {c.get('config')!r}")
                names.add(c.get("config"))
                if not re.fullmatch(r"[A-Za-z0-9._+-]{1,80}", str(c.get("config", ""))):
                    err.append(f"cells[{j}].config has unsafe characters")
                for k in ("episode", "learner"):
                    if k in c and not (isinstance(c[k], dict) and isinstance(c[k].get("factory"), str)
                                       and ":" in c[k]["factory"]):
                        err.append(f"cells[{j}].{k}.factory must be 'module:qualname'")
                ev = c.get("eval", {})
                if ev.get("leak_answers_to") and not c.get("negative_control"):
                    err.append(f"cells[{j}] opens a leak channel without negative_control: true")
    return err


def git_state(root: str = RESEARCH_ROOT) -> tuple[str, bool]:
    try:
        commit = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True,
                                timeout=30).stdout.strip()
        dirty = bool(subprocess.run(["git", "--no-optional-locks", "-C", root, "status", "--porcelain", "--", "src"],
                                    capture_output=True, text=True, timeout=60).stdout.strip())
        return commit or "unknown", dirty
    except Exception:
        return "unknown", True


def code_digest(root: str = os.path.join(SRC_ROOT, "clr")) -> str:
    """sha256 over (relative path, file sha256) of every .py file of the clr package: identifies the exact code even
    when it is not committed yet."""
    h = hashlib.sha256()
    for d, _, files in sorted(os.walk(root)):
        if "__pycache__" in d:
            continue
        for f in sorted(files):
            if f.endswith(".py"):
                p = os.path.join(d, f)
                with open(p, "rb") as fh:
                    h.update(f"{os.path.relpath(p, root)}\t{hashlib.sha256(fh.read()).hexdigest()}\n".encode())
    return h.hexdigest()


EVALX_DEPS = ("evalx", "core.py", "metrics.py", "verify.py", "analytic.py", "streams.py", "neural.py",
              "neural_base.py", "neural_basic.py", "neural_replay.py", "neural_constrained.py", "neural_expand.py",
              "neural_plastic.py", "__init__.py")


def evalx_digest(root: str = os.path.join(SRC_ROOT, "clr")) -> str:
    """Digest of the evaluator stack only (clr.evalx + the shared modules it and the standard learners import).
    `code_digest` covers the whole clr package and therefore changes whenever another team adds a module."""
    h = hashlib.sha256()
    for name in EVALX_DEPS:
        p = os.path.join(root, name)
        files = [p] if os.path.isfile(p) else sorted(os.path.join(d, f) for d, _, fs in os.walk(p)
                                                      if "__pycache__" not in d for f in fs if f.endswith(".py"))
        for f in sorted(files):
            with open(f, "rb") as fh:
                h.update(f"{os.path.relpath(f, root)}\t{hashlib.sha256(fh.read()).hexdigest()}\n".encode())
    return h.hexdigest()


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def append_event(event: dict, registry: str = DEFAULT_REGISTRY) -> dict:
    if event.get("event") not in EVENTS:
        raise ValueError(f"event must be one of {EVENTS}")
    os.makedirs(os.path.dirname(registry), exist_ok=True)
    commit, dirty = git_state()
    ev = {"exp_id": event["exp_id"], "version": int(event.get("version", 1)), "event": event["event"],
          "time": _now(), "git_commit": commit, "git_dirty": dirty, "code_digest": code_digest(),
          "evalx_digest": evalx_digest(),
          "manifest_sha256": event.get("manifest_sha256"), "actor": event.get("actor", "unknown")}
    for k, v in event.items():
        if k not in ev:
            ev[k] = v
    with open(registry, "a+b") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.seek(0)
            lines = [ln for ln in f.read().split(b"\n") if ln.strip()]
            ev["prev_sha256"] = hashlib.sha256(lines[-1]).hexdigest() if lines else None
            f.seek(0, os.SEEK_END)
            f.write(json.dumps(ev, sort_keys=True).encode() + b"\n")
            f.flush()
            os.fsync(f.fileno())
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
    return ev


def read_events(registry: str = DEFAULT_REGISTRY, exp_id: Optional[str] = None) -> list[dict]:
    if not os.path.exists(registry):
        return []
    out = []
    with open(registry, "rb") as f:
        for ln in f.read().split(b"\n"):
            if ln.strip():
                d = json.loads(ln)
                if exp_id is None or d.get("exp_id") == exp_id:
                    out.append(d)
    return out


def verify_chain(registry: str = DEFAULT_REGISTRY) -> list[str]:
    problems = []
    with open(registry, "rb") as f:
        lines = [ln for ln in f.read().split(b"\n") if ln.strip()]
    for j, ln in enumerate(lines):
        try:
            d = json.loads(ln)
        except json.JSONDecodeError:
            problems.append(f"line {j + 1}: not JSON")
            continue
        want = hashlib.sha256(lines[j - 1]).hexdigest() if j else None
        if "prev_sha256" not in d:
            problems.append(f"line {j + 1}: no prev_sha256 (appended without this tool)")
        elif d["prev_sha256"] != want:
            problems.append(f"line {j + 1}: chain broken (prev_sha256 does not match line {j})")
    return problems


def current_manifest_sha(exp_id: str, registry: str = DEFAULT_REGISTRY) -> Optional[str]:
    sha = None
    for e in read_events(registry, exp_id):
        if e["event"] in ("registered", "deviation") and e.get("manifest_sha256"):
            sha = e["manifest_sha256"]
    return sha


def status(exp_id: str, registry: str = DEFAULT_REGISTRY) -> Optional[str]:
    st = None
    for e in read_events(registry, exp_id):
        st = {"registered": "registered", "started": "running", "completed": "completed", "failed": "failed"}.get(
            e["event"], st)
    return st


def load_manifest(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def register(manifest_path: str, registry: str = DEFAULT_REGISTRY, actor: str = "EVAL-HARDEN",
             runnable: bool = False) -> dict:
    m = load_manifest(manifest_path)
    errs = validate_manifest(m, runnable=runnable)
    if errs:
        raise ValueError("invalid manifest:\n  " + "\n  ".join(errs))
    sha = canonical_sha(m)
    prev = current_manifest_sha(m["exp_id"], registry)
    if prev is not None:
        if prev == sha:
            return {"already_registered": True, "manifest_sha256": sha}
        raise ValueError(f"{m['exp_id']} is registered with manifest {prev[:12]}; the file now hashes to {sha[:12]}. "
                         "Record a deviation (python -m clr.evalx.registry deviation ...) instead of re-registering.")
    md = os.path.join(os.path.dirname(manifest_path), "MANIFEST.md")
    if not os.path.exists(md):
        tmp = md + ".tmp"
        with open(tmp, "w") as f:
            f.write(render_markdown(m, sha))
        os.replace(tmp, md)
    return append_event({"exp_id": m["exp_id"], "version": m["version"], "event": "registered",
                         "manifest_sha256": sha, "actor": actor,
                         "manifest_path": os.path.relpath(os.path.abspath(manifest_path), RESEARCH_ROOT)}, registry)


def deviation(manifest_path: str, reason: str, registry: str = DEFAULT_REGISTRY, actor: str = "EVAL-HARDEN") -> dict:
    m = load_manifest(manifest_path)
    errs = validate_manifest(m)
    if errs:
        raise ValueError("invalid manifest:\n  " + "\n  ".join(errs))
    return append_event({"exp_id": m["exp_id"], "version": m["version"], "event": "deviation",
                         "manifest_sha256": canonical_sha(m), "actor": actor, "reason": reason}, registry)


def render_markdown(m: dict, sha: str) -> str:
    def j(o):
        return "```json\n" + json.dumps(o, indent=1, sort_keys=True) + "\n```"
    parts = [f"# {m['exp_id']} (v{m['version']}) — registered manifest", "",
             f"Machine-readable twin: `manifest.json` (canonical sha256 `{sha}`). Registered with "
             "`python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.", "",
             f"**Question.** {m['question']}", "", f"**Hypothesis.** {m['hypothesis']}", "",
             f"**Refutation criterion.** {m['refutation']}", "", f"**Git commit at registration.** `{m['git_commit']}`",
             "", "**Architecture configuration.**", j(m["architecture"]), "", "**Environment configuration.**",
             j(m["environment"]), "", "**Seeds.**", j(m["seeds"]), "", "**Resource budget.**", j(m["budget"]), "",
             "**Dependencies.**", j(m["dependencies"]), "", f"**Training command.** `{m['train_command']}`", "",
             f"**Evaluation command.** `{m['eval_command']}`", "", "**Expected outputs.**"]
    parts += [f"- {o}" for o in m["expected_outputs"]]
    parts += ["", f"**Status at registration.** {m['status']}", "", "**Deviations.** " +
              ("none at registration" if not m["deviations"] else "")]
    parts += [f"- {d}" for d in m["deviations"]]
    return "\n".join(parts) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m clr.evalx.registry")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register")
    r.add_argument("manifest")
    r.add_argument("--registry", default=DEFAULT_REGISTRY)
    r.add_argument("--actor", default="EVAL-HARDEN")
    r.add_argument("--runnable", action="store_true")
    d = sub.add_parser("deviation")
    d.add_argument("manifest")
    d.add_argument("--reason", required=True)
    d.add_argument("--registry", default=DEFAULT_REGISTRY)
    d.add_argument("--actor", default="EVAL-HARDEN")
    s = sub.add_parser("status")
    s.add_argument("exp_id")
    s.add_argument("--registry", default=DEFAULT_REGISTRY)
    v = sub.add_parser("verify")
    v.add_argument("--registry", default=DEFAULT_REGISTRY)
    c = sub.add_parser("validate")
    c.add_argument("manifest")
    c.add_argument("--runnable", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "register":
        print(json.dumps(register(a.manifest, a.registry, a.actor, a.runnable), indent=1))
    elif a.cmd == "deviation":
        print(json.dumps(deviation(a.manifest, a.reason, a.registry, a.actor), indent=1))
    elif a.cmd == "status":
        print(status(a.exp_id, a.registry))
    elif a.cmd == "verify":
        p = verify_chain(a.registry)
        print("\n".join(p) if p else "chain OK")
        return 1 if p else 0
    elif a.cmd == "validate":
        e = validate_manifest(load_manifest(a.manifest), a.runnable)
        print("\n".join(e) if e else "valid")
        return 1 if e else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())

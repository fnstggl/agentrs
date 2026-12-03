#!/usr/bin/env python3
"""Export CAM Live's recorded run logs into the repository for browsing on GitHub (operator request 2026-12-03).

    python cam_live/tools/export_live_logs.py --out <checkout> [--register RUN_DIR=N ...] [RUN_DIR ...]

For every registered run (``<out>/cam_live/docs/evidence/live/runs.json``: run directory name -> run number) and every
RUN_DIR given, the run's own records - decisions.jsonl, events.jsonl, learning_updates.jsonl, meta_updates.jsonl,
predictions.jsonl, experiments.jsonl, obstacles.jsonl, whichever exist - are copied, line by line and unchanged except
for the scrub below, into ``cam_live/docs/evidence/live/run-NN_<run directory>/<file>/part-NNNN.jsonl``.

* Parts hold whole lines and at most ``--part-bytes`` (900 kB, below what GitHub displays in the browser; a single
  longer line gets a part of its own). The logs are append-only, so a part is final once the next one exists and a
  periodic export rewrites only the last part of a file that grew: git history grows by what the run wrote.
* Scrub (on top of the runtime's own redaction, which already writes [REDACTED:...] for addresses and secrets): the
  literal values of the instance's credentials (GitHub, Discord, AgentMail, git credentials, the operator's signing
  key) and of every value in the runs' credential vaults (account passwords, stored verification codes; values of fewer
  than 8 characters only where they stand alone, not inside longer numbers), token shapes, e-mail addresses and
  non-local IPv4 addresses. Every scrubbed line is checked to still be valid JSON. Counts per rule go into the
  manifest. Discord members appear in the records only as pseudonyms (member:<hash>) written by the runtime.
* ``README.md`` per run (files, parts, line ranges, a decision index: time, selection mode, chosen operation, reasoning
  finished) and ``manifest.json`` (sizes, sha256, the source files' size and mtime - an unchanged run is skipped).

Reads the run directories only; no model, no GPU, no effect on a running agent.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Tuple

FILES = ("decisions", "events", "learning_updates", "meta_updates", "predictions", "experiments", "obstacles")
EVIDENCE = os.path.join("cam_live", "docs", "evidence", "live")
PART_BYTES = 900_000
LIVE_ROOT = "/workspace/agentrs/runs/cam_live/live"
SECRET_FILES = ("/root/.secrets/github_token", "/root/.config/camlive/discord_bot_token",
                "/root/.config/camlive/agentmail_api_key")
DESCRIPTIONS = {
    "decisions": "one line per decision: the candidates considered (with their provenance), CAM's native reasoning "
                 "(each sample's beginning and end), the backbone's proposals, the selection rule's probabilities "
                 "(LCL: p_base, utilities, support, the ordinary / experiment / probe / diverse distributions, the mode "
                 "drawn), the chosen action, predictions and the decision diagnostics (timing, offer, prompt fit)",
    "events": "the runtime's event log: actions started and their results, observations, authorization decisions, "
              "verified outcomes, budget reviews, checkpoints, operator commands, errors",
    "learning_updates": "every neural learning update: losses, gradient norms, parameter groups, behavioural change",
    "meta_updates": "updates of the learned reward (meta-learning)",
    "predictions": "the predictions registered for later verification and their resolution",
    "experiments": "designated experiments",
    "obstacles": "obstacles CAM met (refusals, unavailable resources, failures) as recorded",
}

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_IPV4 = re.compile(r"(?<![\d.])((?:25[0-5]|2[0-4]\d|1?\d?\d)\.(?:25[0-5]|2[0-4]\d|1?\d?\d)\."
                   r"(?:25[0-5]|2[0-4]\d|1?\d?\d)\.(?:25[0-5]|2[0-4]\d|1?\d?\d))(?![\d.])")
_TOKENS = [re.compile(r"github_pat_[A-Za-z0-9_]{40,}"), re.compile(r"ghp_[A-Za-z0-9]{30,}"),
           re.compile(r"[MN][A-Za-z0-9_-]{23,25}\.[A-Za-z0-9_-]{6}\.[A-Za-z0-9_-]{27,40}"),
           re.compile(r"(?<=[Bb]earer )[A-Za-z0-9._~+/=-]{16,}"),
           re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[^\"]*?-----END [A-Z ]*PRIVATE KEY-----")]


def _local_ip(ip: str) -> bool:
    a, b = (int(x) for x in ip.split(".")[:2])
    return a in (0, 10, 127) or (a == 192 and b == 168) or (a == 172 and 16 <= b <= 31) or (a == 169 and b == 254)


def secret_values() -> List[str]:
    vals: List[str] = []
    for f in SECRET_FILES:
        try:
            vals.append(open(f).read().strip())
        except OSError:
            pass
    try:
        for line in open("/root/.secrets/git-credentials"):
            m = re.search(r"://[^:/]*:([^@]+)@", line)
            if m:
                vals.append(m.group(1))
    except OSError:
        pass
    try:
        for line in open("/root/.config/camlive/operator_ed25519"):
            if len(line.strip()) > 30 and "PRIVATE" not in line:
                vals.append(line.strip())
    except OSError:
        pass
    for p in glob.glob(os.path.join(LIVE_ROOT, "*", "vault", "*.json")) + \
            glob.glob("/root/.config/camlive/accounts/*.secret.json"):
        try:
            v = json.load(open(p)).get("value")
        except (OSError, ValueError):
            continue
        if isinstance(v, str) and len(v) >= 5:
            vals.append(v)
    return sorted({v for v in vals if v and len(v) >= 5}, key=len, reverse=True)


class Scrubber:
    def __init__(self, secrets: List[str]):
        self.long = [s for s in secrets if len(s) >= 8]
        short = [re.escape(s) for s in secrets if len(s) < 8]
        self.short = re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(short) + r")(?![A-Za-z0-9])") if short else None
        self.counts: Dict[str, int] = {}

    def _n(self, k: str, n: int) -> None:
        if n:
            self.counts[k] = self.counts.get(k, 0) + n

    def line(self, s: str) -> str:
        for v in self.long:
            if v in s:
                self._n("secret", s.count(v))
                s = s.replace(v, "[REDACTED:secret]")
        if self.short is not None:
            s, n = self.short.subn("[REDACTED:secret]", s)
            self._n("secret_short", n)
        for r in _TOKENS:
            s, n = r.subn("[REDACTED:token]", s)
            self._n("token", n)
        s, n = _EMAIL.subn("[REDACTED:email]", s)
        self._n("email", n)

        def ip(m: "re.Match[str]") -> str:
            if _local_ip(m.group(1)):
                return m.group(0)
            self._n("ipv4", 1)
            return "[REDACTED:ipv4]"
        return _IPV4.sub(ip, s)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _write_if_changed(path: str, data: bytes) -> bool:
    try:
        with open(path, "rb") as f:
            if f.read() == data:
                return False
    except OSError:
        pass
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)
    return True


def split_parts(lines: List[bytes], limit: int) -> List[Tuple[int, int, bytes]]:
    """(first line, last line, bytes) per part: whole lines, at most ``limit`` bytes unless one line is longer."""
    parts: List[Tuple[int, int, bytes]] = []
    cur: List[bytes] = []
    size, first = 0, 1
    for i, ln in enumerate(lines, 1):
        if cur and size + len(ln) > limit:
            parts.append((first, i - 1, b"".join(cur)))
            cur, size, first = [], 0, i
        cur.append(ln)
        size += len(ln)
    if cur:
        parts.append((first, first + len(cur) - 1, b"".join(cur)))
    return parts


def _decision_rows(lines: List[bytes], parts: List[Tuple[int, int, bytes]]) -> List[str]:
    rows = []
    part_of = {}
    for k, (a, b, _) in enumerate(parts, 1):
        for i in range(a, b + 1):
            part_of[i] = k
    for i, ln in enumerate(lines, 1):
        try:
            d = json.loads(ln)["data"]["decision"]
        except (ValueError, KeyError, TypeError):
            continue
        cands = d.get("candidates") or []
        ci = d.get("chosen_index")
        op = cands[ci]["action"]["operation"] if isinstance(ci, int) and 0 <= ci < len(cands) else ""
        sel = (d.get("diagnostics") or {}).get("selection") or {}
        lcl = sel.get("lcl") if isinstance(sel, dict) else None
        mode = (lcl or {}).get("mode", "") if isinstance(lcl, dict) else ""
        g = (d.get("diagnostics") or {}).get("generation") or {}
        fin = g.get("think_finished") or []
        ts = d.get("ts")
        when = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(float(ts))) if ts else ""
        rows.append(f"| {i} | {when} | {mode} | `{op}` | {sum(map(bool, fin))}/{len(fin)} | "
                    f"[part {part_of.get(i, 0):04d}](decisions/part-{part_of.get(i, 0):04d}.jsonl) |")
    return rows


def export_run(run_dir: str, number: int, out: str, limit: int, scrub: Scrubber, force: bool = False) -> Dict[str, Any]:
    name = os.path.basename(os.path.normpath(run_dir))
    dest = os.path.join(out, EVIDENCE, f"run-{number:02d}_{name}")
    man_path = os.path.join(dest, "manifest.json")
    try:
        old = json.load(open(man_path))
    except (OSError, ValueError):
        old = {}
    src_sig = {}
    for f in FILES:
        p = os.path.join(run_dir, f + ".jsonl")
        if os.path.exists(p):
            st = os.stat(p)
            src_sig[f] = [st.st_size, int(st.st_mtime)]
    if not force and old.get("source") == src_sig:
        return {"run": name, "changed": False}
    scrub.counts = {}
    files: Dict[str, Any] = {}
    changed = 0
    readme_files, index_rows = [], []
    for f in FILES:
        p = os.path.join(run_dir, f + ".jsonl")
        if not os.path.exists(p):
            continue
        raw = open(p, "rb").read()
        cut = raw.rfind(b"\n") + 1            # only complete lines (the runtime may be writing the last one)
        lines: List[bytes] = []
        invalid = 0
        for ln in raw[:cut].splitlines(keepends=True):
            if not ln.strip():
                continue
            s = scrub.line(ln.decode("utf-8", errors="replace"))
            try:
                json.loads(s)
            except ValueError:
                invalid += 1
            lines.append(s.encode("utf-8"))
        parts = split_parts(lines, limit)
        plist = []
        for k, (a, b, data) in enumerate(parts, 1):
            pp = os.path.join(dest, f, f"part-{k:04d}.jsonl")
            changed += _write_if_changed(pp, data)
            plist.append({"part": f"{f}/part-{k:04d}.jsonl", "lines": [a, b], "bytes": len(data), "sha256": _sha(data)})
        for extra in sorted(glob.glob(os.path.join(dest, f, "part-*.jsonl")))[len(parts):]:
            os.remove(extra)
            changed += 1
        files[f] = {"lines": len(lines), "bytes": sum(len(x) for x in lines), "parts": plist,
                    "invalid_json_lines": invalid}
        links = ", ".join(f"[{q['part'].split('/')[-1]}]({q['part']}) ({q['lines'][0]}-{q['lines'][1]})"
                          for q in plist)
        readme_files.append(f"### {f}.jsonl — {len(lines)} lines, {files[f]['bytes'] / 1e6:.1f} MB, "
                            f"{len(plist)} part(s)\n\n{DESCRIPTIONS[f]}.\n\n{links}\n")
        if f == "decisions":
            index_rows = _decision_rows(lines, parts)
    absent = [f for f in FILES if f not in files]
    rows = index_rows
    readme = [f"# CAM Live run {number}: `{name}`\n",
              f"CAM's own recorded logs of live run {number} (objective discord-100-live), exported from the run "
              f"directory unchanged except for the scrub described in [../README.md](../README.md). JSON Lines; "
              f"each file is split into parts of at most {limit // 1000} kB (whole lines).\n"]
    readme += ["## Files\n"] + readme_files
    if absent:
        readme.append("Not written by this run: " + ", ".join(f"{f}.jsonl" for f in absent) + ".\n")
    if rows:
        readme += ["## Decisions\n", "Reasoning finished: samples whose reasoning concluded within the budget, of "
                   "those drawn.\n", "| # | time (UTC) | selection mode | chosen operation | reasoning finished | "
                   "record |", "|---|---|---|---|---|---|"] + rows + [""]
    changed += _write_if_changed(os.path.join(dest, "README.md"), "\n".join(readme).encode("utf-8"))
    man = {"run": name, "number": number, "source_dir": run_dir, "source": src_sig, "part_bytes": limit,
           "files": files, "scrubbed": dict(scrub.counts),
           "exported_at": old.get("exported_at", "") if not changed else time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                                      time.gmtime())}
    _write_if_changed(man_path, (json.dumps(man, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    return {"run": name, "changed": bool(changed), "files": {k: v["lines"] for k, v in files.items()},
            "scrubbed": dict(scrub.counts), "invalid": {k: v["invalid_json_lines"] for k, v in files.items()
                                                        if v["invalid_json_lines"]}}


INDEX = """# CAM Live run logs

CAM Live's own recorded logs, one directory per live run, kept across run transitions. The current run's logs are
exported every 30 minutes (supervisor program `camlive_logsync`, `cam_live/tools/export_live_logs.py`).

{runs}

Each run directory holds `decisions/`, `events/`, `learning_updates/`, `meta_updates/`, `predictions/`,
`obstacles/` (and `experiments/` when a run writes one) as JSON Lines split into parts of at most 900 kB, a
`README.md` with a decision index and a `manifest.json` (line ranges, sizes, sha256 of every part).

**What was removed.** The runtime already writes its logs with addresses and credentials redacted
(`[REDACTED:...]`) and Discord members as pseudonyms (`member:<hash>`). The export additionally replaces the literal
values of the instance's credentials and of every value in the runs' credential vaults (account passwords, stored
verification codes), token shapes, e-mail addresses and non-local IPv4 addresses; counts per rule are in each
`manifest.json`. Nothing else is changed: no line is added, dropped or rewritten otherwise, and no reasoning is
generated for the export.
"""


def write_index(out: str, reg: Dict[str, int]) -> bool:
    rows = ["| run | directory | decisions |", "|---|---|---|"]
    for name, n in sorted(reg.items(), key=lambda kv: kv[1]):
        d = f"run-{n:02d}_{name}"
        try:
            man = json.load(open(os.path.join(out, EVIDENCE, d, "manifest.json")))
            nd = (man.get("files") or {}).get("decisions", {}).get("lines", "")
        except (OSError, ValueError):
            nd = ""
        rows.append(f"| {n} | [{d}]({d}/README.md) | {nd} |")
    known = {f"run-{n:02d}_{name}" for name, n in reg.items()}
    other = sorted(x for x in os.listdir(os.path.join(out, EVIDENCE))
                   if os.path.isdir(os.path.join(out, EVIDENCE, x)) and x not in known)
    if other:                                  # evidence placed here earlier by hand (planning runs)
        rows += ["", "Earlier evidence in this folder (not exported by this tool): "
                 + ", ".join(f"[{x}]({x})" for x in other) + "."]
    return _write_if_changed(os.path.join(out, EVIDENCE, "README.md"), INDEX.format(runs="\n".join(rows)).encode())


def main(argv: Any = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, help="checkout to write cam_live/docs/evidence/live into")
    ap.add_argument("--register", action="append", default=[], metavar="RUN_DIR=N")
    ap.add_argument("--part-bytes", type=int, default=PART_BYTES)
    ap.add_argument("--force", action="store_true", help="re-export runs whose source files did not change")
    ap.add_argument("runs", nargs="*", help="run directories to export (new ones get the next run number)")
    a = ap.parse_args(argv)
    reg_path = os.path.join(a.out, EVIDENCE, "runs.json")
    try:
        reg: Dict[str, int] = json.load(open(reg_path))
    except (OSError, ValueError):
        reg = {}
    dirs: Dict[str, str] = {}
    for item in a.register:
        d, n = item.rsplit("=", 1)
        reg[os.path.basename(os.path.normpath(d))] = int(n)
        dirs[os.path.basename(os.path.normpath(d))] = os.path.abspath(d)
    for d in a.runs:
        name = os.path.basename(os.path.normpath(d))
        dirs[name] = os.path.abspath(d)
        if name not in reg:
            reg[name] = max(reg.values(), default=0) + 1
    for name in reg:
        dirs.setdefault(name, os.path.join(LIVE_ROOT, name))
    os.makedirs(os.path.join(a.out, EVIDENCE), exist_ok=True)
    _write_if_changed(reg_path, (json.dumps(reg, indent=1, sort_keys=True) + "\n").encode())
    scrub = Scrubber(secret_values())
    out = []
    for name, n in sorted(reg.items(), key=lambda kv: kv[1]):
        if os.path.isdir(dirs[name]):
            out.append(export_run(dirs[name], n, a.out, a.part_bytes, scrub, a.force))
    write_index(a.out, reg)
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())

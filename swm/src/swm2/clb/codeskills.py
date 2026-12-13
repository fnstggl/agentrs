"""Code skills: files the agent wrote in a persistent workspace that ran and preceded a good graded outcome.

For environments whose actions are shell commands. Everything here is read mechanically from the agent's own
commands and their results -- the adapter never executes anything itself, so generated code runs only where the
benchmark runs the agent's commands (its task container):

  * ``files_written(command)``  -- files created by a here-document (``cat <<'EOF' > path`` ...), with their content;
  * ``files_run(command)``      -- scripts executed (``python3 path``, ``bash path``, ``./path``);
  * ``imports(command, names)`` -- registered Python modules imported by code in the command.

The registry (``stores.state['code']``: path -> entry) is updated once per request by ``settle``:
  * a file that ran without error in a request whose outcome was GOOD (not below the median of the outcomes so far)
    is registered / re-verified, with its header documentation, the command that ran it and the outcome;
  * a registered skill that was called in a request whose outcome fell by more than ``DROP`` against the skill's
    previous outcome is FLAGGED (the registry says so and asks for repair); flagged again -> RETIRED;
  * a flagged skill whose next use (or rewrite) precedes a good outcome is repaired: the flag is cleared;
  * a registered skill whose run failed and was not fixed in the same request is flagged.
"""
from __future__ import annotations

import difflib
import hashlib
import posixpath
import re
import statistics
from typing import Any

_HEREDOC = re.compile(
    r"(?:cat|tee)\s*(?:>\s*(?P<p1>[^\s<>|;&]+)\s*)?<<-?\s*['\"]?(?P<tag>[A-Za-z_][A-Za-z0-9_]*)['\"]?"
    r"[ \t]*(?:>\s*(?P<p2>[^\s<>|;&]+))?[^\n]*\n(?P<body>.*?)\n[ \t]*(?P=tag)\b", re.S)
_RUN = re.compile(r"(?:^|[;&|(]\s*|\s)(?:(?:python3?|bash|sh)\s+(?:-[A-Za-z]\s+)*|\./)"
                  r"(?P<path>[\w./-]+\.(?:py|sh))(?P<args>(?:[ \t]+[^;&|<>\n]+)?)")
_INLINE = re.compile(r"python3?\s+(?:-\s*<<-?\s*['\"]?(?P<tag>\w+)['\"]?[^\n]*\n(?P<body>.*?)\n[ \t]*(?P=tag)\b"
                     r"|-c\s+(?P<q>['\"])(?P<code>.*?)(?P=q))", re.S)
_DOC = re.compile(r'^\s*(?:#![^\n]*\n)?\s*(?:"""(.*?)"""|\'\'\'(.*?)\'\'\')', re.S)
_SCORE = re.compile(r"score[^0-9\n-]{0,14}(-?\d+(?:\.\d+)?)", re.I)
DROP = 0.05          # an outcome this much below a skill's previous one counts as worse
DOC_CHARS = 260


def norm(path: str) -> str:
    return posixpath.normpath(path.strip().strip("'\""))


def same_file(a: str, b: str) -> bool:
    """Two spellings of one file: equal after normalisation, or one is the other with leading directories."""
    a, b = norm(a), norm(b)
    return a == b or a.endswith("/" + b) or b.endswith("/" + a)


def files_written(command: str) -> dict[str, str]:
    out = {}
    for m in _HEREDOC.finditer(command):
        p = m.group("p1") or m.group("p2")
        if p:
            out[norm(p)] = m.group("body")
    return out


def files_run(command: str) -> list[tuple[str, str]]:
    stripped = _HEREDOC.sub(" ", command)          # code inside a here-document is not a command line
    return [(norm(m.group("path")), " ".join(m.group(0).split()).lstrip(";&|( ")[:160]) for m in _RUN.finditer(stripped)]


def inline_code_lines(command: str) -> int:
    """Lines of code passed to an interpreter directly (not saved to a file)."""
    return sum(len([ln for ln in (m.group("body") or m.group("code") or "").splitlines() if ln.strip()])
               for m in _INLINE.finditer(command))


def imports(command: str, paths: list[str]) -> list[str]:
    hit = []
    for p in paths:
        mod = posixpath.splitext(posixpath.basename(p))[0]
        if p.endswith(".py") and re.search(rf"\b(?:import|from)\s+(?:[\w.]+\.)?{re.escape(mod)}\b", command):
            hit.append(p)
    return hit


def added_lines(old: str, new: str) -> int:
    a, b = old.splitlines(), new.splitlines()
    return sum(1 for ln in difflib.ndiff(a, b) if ln.startswith("+ ") and ln[2:].strip())


def doc_of(content: str) -> str:
    """The header documentation of a script: its module docstring, else its leading comment lines."""
    m = _DOC.match(content)
    if m:
        text = m.group(1) or m.group(2) or ""
    else:
        lines = []
        for ln in content.splitlines()[:25]:
            s = ln.strip()
            if s.startswith("#!") or not s:
                if lines:
                    break
                continue
            if not s.startswith("#"):
                break
            lines.append(s.lstrip("# "))
        text = " ".join(lines)
    return " ".join(text.split())[:DOC_CHARS]


def outcome_of(feedback: str, verdict: bool | None) -> float | None:
    """The graded outcome of a request as a number: a score stated in its final feedback, else 1 / 0 for a
    confirmed / rejected result, else None."""
    m = _SCORE.search(str(feedback)[:400])
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass
    return None if verdict is None else (1.0 if verdict else 0.0)


def is_good(score: float | None, earlier: list[float]) -> bool:
    if score is None:
        return False
    return score > 0 if not earlier else score >= statistics.median(earlier) - 0.02


class InstanceCode:
    """What one request did with code, collected action by action."""

    def __init__(self, registry: dict[str, Any]) -> None:
        self.available = [p for p, e in registry.items() if e.get("status") != "retired"]
        self.written: dict[str, str] = {}
        self.ran: dict[str, bool] = {}          # path -> did its LAST run succeed
        self.usage: dict[str, str] = {}
        self.called: set[str] = set()           # registered-at-start skills that were run or imported
        self.new_lines = 0
        self.inline_lines = 0

    def _reg(self, path: str) -> str | None:
        return next((p for p in self.available if same_file(p, path)), None)

    def action(self, command: str, ok: bool, known: dict[str, str]) -> None:
        for p, body in files_written(command).items():
            old = self.written.get(p, known.get(p, ""))
            self.new_lines += added_lines(old, body)
            self.written[p] = body
        self.inline_lines += inline_code_lines(command)
        for p, usage in files_run(command):
            self.ran[p] = ok
            self.usage[p] = usage
            if (r := self._reg(p)) is not None:
                self.called.add(r)
        self.called |= set(imports(command, self.available))


def settle(state: dict[str, Any], ic: InstanceCode, t: int, score: float | None) -> dict[str, Any]:
    """Update the registry after a request. -> what happened (for the per-instance record)."""
    reg: dict[str, Any] = state.setdefault("code", {})
    files: dict[str, str] = state.setdefault("files", {})       # last known content of every file the agent wrote
    scores: list[float] = state.setdefault("outcomes", [])
    good = is_good(score, scores)
    ev: dict[str, list[str]] = {"registered": [], "reverified": [], "flagged": [], "retired": [], "repaired": []}
    files.update(ic.written)
    for p, ok in ic.ran.items():
        key = next((r for r in reg if same_file(r, p)), None)
        content = next((c for f, c in files.items() if same_file(f, p)), None)
        if key is None:
            if ok and good and content is not None:
                reg[p] = {"text": doc_of(content), "lines": len(content.splitlines()), "t": t, "written_t": t,
                          "sha": hashlib.sha256(content.encode()).hexdigest()[:12], "usage": ic.usage.get(p, ""),
                          "outcomes": [[t, score]], "calls": [], "status": "ok"}
                ev["registered"].append(p)
            continue
        e = reg[key]
        if e["status"] == "retired":
            continue
        rewritten = any(same_file(key, w) for w in ic.written)
        if content is not None and rewritten:
            e.update(lines=len(content.splitlines()), sha=hashlib.sha256(content.encode()).hexdigest()[:12])
            if not e.get("doc_by_learner"):
                e["text"] = doc_of(content) or e["text"]
        prev = e["outcomes"][-1][1] if e["outcomes"] else None
        if key in ic.called:
            e["calls"].append(t)
        if not ok:
            e.update(status="flagged", flag=f"its run failed at t={t} and was not fixed there")
            ev["flagged"].append(key)
        elif score is not None and prev is not None and score < prev - DROP and not good:
            if e["status"] == "flagged":
                e.update(status="retired", flag=f"outcome fell again at t={t} ({prev:.2f} -> {score:.2f})")
                ev["retired"].append(key)
            else:
                e.update(status="flagged", flag=f"its use at t={t} preceded a worse outcome ({prev:.2f} -> {score:.2f})")
                ev["flagged"].append(key)
            e["outcomes"].append([t, score])
        else:
            if e["status"] == "flagged" and good:
                e["status"] = "ok"
                e.pop("flag", None)
                ev["repaired"].append(key)
            if score is not None:
                e["outcomes"].append([t, score])
            if good:
                e["t"] = t
                e["usage"] = ic.usage.get(p, e.get("usage", ""))
                ev["reverified"].append(key)
    if score is not None:
        scores.append(score)
    return {k: v for k, v in ev.items() if v}


_VERSION = re.compile(r"(?:[._-]?v?\d+|[._-](?:new|old|final|copy|fixed|updated|improved))+$", re.I)
SIMILAR = 0.5


def stem(path: str) -> str:
    """A file's name without directory, extension and version-like endings (x_v2.py, x2.py, x_final.py -> x)."""
    base = posixpath.splitext(posixpath.basename(norm(path)))[0]
    return _VERSION.sub("", base) or base


def near_copy(path: str, content: str, registry: dict[str, Any], files: dict[str, str]) -> tuple[str, float] | None:
    """Is a NEW file a near copy of a registered skill (same name up to a version ending, or at least ``SIMILAR``
    of its text)? -> (the skill's path, similarity), or None. A write to the skill's own path is an edit, not a copy."""
    best = None
    for r, e in registry.items():
        if e.get("status") == "retired":
            continue
        if same_file(r, path):
            return None
        old = next((c for f, c in files.items() if same_file(f, r)), "")
        ratio = difflib.SequenceMatcher(None, old, content).ratio() if old else 0.0
        if (stem(r) == stem(path) or ratio >= SIMILAR) and (best is None or ratio > best[1]):
            best = (r, ratio)
    return best


def line(path: str, e: dict[str, Any]) -> str:
    oc = " -> ".join(f"{s:.2f}" for _, s in e["outcomes"][-3:])
    flag = f" {e['status'].upper()} ({e.get('flag', '')}): repair it before relying on it;" if e["status"] == "flagged" else ""
    return (f"- {path} [{e['lines']} lines; verified t={e['t']}; outcomes {oc}; called in {len(e['calls'])} later "
            f"requests]{flag} {e['text'] or '(no header documentation)'} | run: {e.get('usage', '')}")


__all__ = ["DROP", "SIMILAR", "near_copy", "stem", "InstanceCode", "added_lines", "doc_of", "files_run", "files_written", "imports",
           "inline_code_lines", "is_good", "line", "outcome_of", "same_file", "settle"]

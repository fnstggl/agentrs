"""Read-only internet research objectives (Workstream A, operator redirection 2026-11-29b sections 2 and 4): the
evidence source of their ``metric_threshold`` verifier.

``research.grounded_answer`` is 1 when ``answer.txt`` in the run's sandbox workspace contains the address of a page
that this run's browser retrieved and every value the answer states (the tokens of its non-address lines that
carry a digit, e.g. a version or a date) appears in that page's text as the environment recorded it (the
``env.observation`` records of the run's events log); else 0. It measures research grounded in a page actually
read - not whether the page is right, which the operator can check from the cited address. The source contacts
nothing: it reads CAM's own records only. Evaluation code, never shown to CAM."""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional

from ..contracts import Quantity

_URL = re.compile(r"https?://[^\s<>\"')\]]+")
_VALUE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.:/\-]*\d[A-Za-z0-9.:/\-]*")


def _norm_url(u: str) -> str:
    return u.rstrip("/.,;").split("#")[0]


def page_texts(events_paths: List[str]) -> Dict[str, str]:
    """address -> concatenated text of every page / document observation recorded in the events logs."""
    out: Dict[str, str] = {}
    for p in events_paths:
        try:
            f = open(p, encoding="utf-8", errors="replace")
        except OSError:
            continue
        with f:
            for line in f:
                if '"env.observation"' not in line:
                    continue
                try:
                    o = (json.loads(line).get("observation") or {})
                except ValueError:
                    continue
                if o.get("kind") not in ("page", "document"):
                    continue
                d = o.get("data") if isinstance(o.get("data"), dict) else {}
                urls = {str(x) for x in (d.get("url"), d.get("final_url"), (o.get("provenance") or {}).get("uri"))
                        if isinstance(x, str) and x.startswith("http")}
                for u in urls:
                    out[_norm_url(u)] = out.get(_norm_url(u), "") + "\n" + str(o.get("text") or "")
    return out


def grounded(answer: str, pages: Dict[str, str]) -> Dict[str, Any]:
    cited = [_norm_url(u) for u in _URL.findall(answer)]
    rest = _URL.sub(" ", answer)
    values = sorted({v.strip(".:/-") for v in _VALUE.findall(rest) if len(v.strip(".:/-")) >= 2})
    for u in cited:
        txt = pages.get(u)
        if txt is None:
            continue
        missing = [v for v in values if v not in txt]
        if values and not missing:
            return {"value": 1.0, "cited": u, "values": values}
    return {"value": 0.0, "cited": cited[:3], "values": values,
            "retrieved": any(u in pages for u in cited)}


class GroundedAnswerSource:
    """Metric source (``runtime.verifier.MetricThresholdVerifier``) of ``research.grounded_answer``."""
    live = True

    def __init__(self, workspace: str, events_paths: List[str], name: str = "research:grounded_answer"):
        self.workspace, self.events_paths, self.name = workspace, list(events_paths), name
        self.last: Dict[str, Any] = {}

    def read(self) -> List[Quantity]:
        try:
            with open(os.path.join(self.workspace, "answer.txt"), encoding="utf-8", errors="replace") as f:
                ans = f.read(20000)
        except OSError:
            return [Quantity("research.grounded_answer", 0.0)]
        self.last = grounded(ans, page_texts(self.events_paths))
        return [Quantity("research.grounded_answer", float(self.last["value"]))]


def grounded_answer_source(task: Any, run_dir: str, workspace: Optional[str] = None) -> GroundedAnswerSource:
    """``success.evidence_source`` factory (``runtime.verifier.source_from_spec``): the run's sandbox workspace and
    its environment events log(s)."""
    from ..harness.factories import default_sandbox_workspace
    from ..contracts import RunFiles
    ws = workspace or default_sandbox_workspace(run_dir)
    paths = [os.path.join(run_dir, RunFiles.EVENTS)]
    exec_dir = os.path.join(run_dir, "exec")
    if os.path.isdir(exec_dir):
        paths.append(os.path.join(exec_dir, RunFiles.EVENTS))
    return GroundedAnswerSource(ws, paths)

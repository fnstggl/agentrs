"""Extrapolation detector (hypothesis X): a demo-verified program is suspect on a test input if, on that input, it
executes program lines or control-flow arcs that no demonstration ever exercised. Label-free; sandboxed."""
from __future__ import annotations

import json
from typing import Any

from swm2.carc.sandbox import run_programs

WRAP = r'''
import sys as _sys
_SRC = __SRC__
_DEMOS = __DEMOS__
_TESTS = __TESTS__
_ns = {"__name__": "prog"}
exec(compile(_SRC, "<prog>", "exec"), _ns)
_f = _ns["transform"]

def _trace_run(g):
    lines, arcs = set(), set()
    last = [None]
    def tr(frame, event, arg):
        if frame.f_code.co_filename != "<prog>":
            return tr
        if event == "line":
            ln = (frame.f_code.co_name, frame.f_lineno)
            lines.add(ln)
            if last[0] is not None:
                arcs.add((last[0], ln))
            last[0] = ln
        return tr
    _sys.settrace(tr)
    try:
        _f([r[:] for r in g])
    except BaseException:
        pass
    finally:
        _sys.settrace(None)
    return lines, arcs

_DL, _DA = set(), set()
for _x in _DEMOS:
    _l, _a = _trace_run(_x)
    _DL |= _l
    _DA |= _a

def transform(arg):
    l, a = _trace_run(_TESTS[arg["i"]])
    nl, na = len(l - _DL), len(a - _DA)
    return [[min(9, nl), min(9, na), min(9, len(l) // 10)]]
'''


def novelty(program: str, lib_src: str, demos: list[Any], tests: list[Any]) -> list[tuple[int, int]] | None:
    src = (lib_src + "\n\n" + program) if lib_src else program
    w = (WRAP.replace("__SRC__", json.dumps(src)).replace("__DEMOS__", json.dumps(demos))
         .replace("__TESTS__", json.dumps(tests)))
    res = run_programs([w], [{"i": i} for i in range(len(tests))], wall_s=60, call_s=20)[0]
    if any(e is not None for _, e in res):
        return None
    return [(g[0][0], g[0][1]) for g, _ in res]


__all__ = ["novelty"]

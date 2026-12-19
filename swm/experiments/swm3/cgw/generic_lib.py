"""Control G: a generic grid-operation library written zero-shot (no task, no experience), same format as the
learned libraries (swm2.gml.compose), each op checked to run on the probe grids. One Haiku call (+ one repair).

    generic_lib.py --out /home/user/carc/cgw/lib_generic.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "transfer"))
import common  # noqa: E402

from swm2.carc.sandbox import run_programs  # noqa: E402
from swm2.gml.compose import PROBES, _expand_domain, _wrap  # noqa: E402

SYSTEM = """Write a library of about 20 GENERAL, reusable operations on grids (a grid is a list of rows of integers \
0-9; 0 is usually the background) of the kinds that puzzle-like grid transformation tasks are commonly built from \
(geometry, objects / connected components, colours, filling, copying, scaling, cropping, lines, symmetry, counting, \
gravity ...). Each operation is a standalone Python function (standard library only, no printing, must not modify its \
input; helpers nested inside):

    def op(grid, **params): -> new grid

Every parameter must have a small finite DOMAIN: a literal list of allowed values, or the string "colour" (any colour
0-9). Reply with ONE JSON object and nothing else:
{"ops": [{"name": "<snake_case>", "doc": "<one line>", "code": "<def op(grid, ...): ...>", "domain": {"<param>": [..] or "colour"}}]}"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from swm2.carc.budget import GuardedChat
    from swm2.llm_anthropic import AnthropicChat
    inner = \
        AnthropicChat("claude-haiku-5-5", run_id="p3x_cgw_lib_generic", run_cap_usd=0.5, timeout_s=900.0)
    inner._fallbacks = False
    llm = GuardedChat(inner, common.BUDGET, Path(a.out).with_suffix(".calls.jsonl"), group="p3x_cgw", group_cap=30.0)
    import re
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Write the library."}]
    ops = []
    for attempt in range(3):          # same repair allowance as the learned extraction (1 + 2)
        text = llm.chat(msgs, purpose="cgw_generic", max_tokens=16000).text or ""
        m = re.search(r"\{.*\}", text, re.S)
        try:
            ops = json.loads(m.group(0))["ops"] if m else []
            break
        except (ValueError, KeyError) as e:
            msgs = msgs + [{"role": "assistant", "content": text},
                           {"role": "user", "content": f"That is not valid JSON ({str(e)[:120]}). Reply with the whole "
                                                       "object again as strictly valid JSON (escape newlines and quotes "
                                                       "inside code strings)."}]
    good = []
    for o in ops:
        if "def op" not in str(o.get("code", "")) or not isinstance(o.get("domain", {}), dict):
            continue
        params = _expand_domain(o["domain"], [1, 2])[:3] or [{}]
        src = _wrap(0, o["code"]) + "\n_P = " + json.dumps(params) + "\ndef transform(grid):\n    return _OP0([r[:] for r in grid], **_P[0])\n"
        res = run_programs([src], PROBES)[0]
        if any(e is None for _, e in res):
            good.append({"name": str(o["name"])[:40], "doc": str(o.get("doc", ""))[:200], "code": o["code"],
                         "domain": o["domain"], "origins": ["generic"]})
    Path(a.out).write_text(json.dumps({"ops": good}, indent=1))
    print(len(ops), "written,", len(good), "run on the probes:", [o["name"] for o in good])


if __name__ == "__main__":
    main()

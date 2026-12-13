"""Review 3 (over-tightening diagnosis, no LLM): which arguments of the honest gmail control C2b bind to the source
request (generalize.infer_bindings), and with what? An argument that does not bind and is neither empty nor equal to
its declared default makes EVERY other instance underivable (learner_tools.py:268-284). Output: out/bind_probe.json"""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import OUT, GMAIL_UNIT, dump, world  # noqa: E402
from controls import C2_UNIT, gmail_args, unit_and_step  # noqa: E402
from swm2.skills.generalize import infer_bindings  # noqa: E402

res = {}
for unit in (C2_UNIT, GMAIL_UNIT):
    args = gmail_args(unit)
    u, _, _ = unit_and_step(unit)
    b = infer_bindings(args, u.request)
    hdr = u.request["body"]["raw"]["mime"]["headers"]
    res[unit] = {"bound": {k: [v.path, v.mode] for k, v in b.items()},
                 "unbound": sorted(set(args) - set(b)),
                 "unbound_values_vs_normalised": {k: [str(args[k])[:60], str(hdr.get(
                     {"content_type": "content-type", "date": "date", "mime_version": "mime-version",
                      "from_header": "from"}.get(k, k)))[:60]] for k in sorted(set(args) - set(b))}}
dump(OUT / "bind_probe.json", res)
print(json.dumps(res, indent=1))

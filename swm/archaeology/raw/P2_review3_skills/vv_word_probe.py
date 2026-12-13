"""Review 3 (over-tightening diagnosis, no LLM): which varying values make the multi-instance literal hold fire on
the honest controls C2 ("Date: ") and C4 (Sheets URL / "values")? For each unit family, the generic request paths
whose values differ across instances, and the single words among their values that the review-2 fix-7 whole-word
rule (static_gate.py:208, 220-221) would match inside a literal. Output: out/vv_word_probe.json."""
from __future__ import annotations
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import OUT, dump, world  # noqa: E402
from swm2.skills.equivalence import norm_value  # noqa: E402
from swm2.skills.generalize import _generic, _req_leaves, anti_unify  # noqa: E402
from swm2.skills.learner_tools import SkillsKit  # noqa: E402

w = world()
kit = SkillsKit(None, w["ad"], None, None, None, traces=w["store"], learner_run="x")
out = {}
for key in ("gmail.users.messages.send|raw", "slack.chat.postMessage|channel,text",
            "sheets.spreadsheets.values.update|majorDimension,range,values"):
    reqs = [u.request for u in kit.same_key(key)]
    _, varying = anti_unify(reqs)
    per = []
    for r in reqs:
        d = {}
        for p, v in _req_leaves(r):
            d.setdefault(_generic(p), set()).add(json.dumps(norm_value(v), sort_keys=True, default=str))
        per.append(d)
    words = sorted(v for v in {str(x).lower() for x in varying} if len(v) >= 4 and re.fullmatch(r"[^\W\d_][\w-]*", v))
    paths = {}
    for p in sorted(set().union(*per)):
        vals = [d.get(p) for d in per]
        if not all(v is not None and v == vals[0] for v in vals):
            ws = sorted({json.loads(x).lower() for v in vals for x in (v or ()) if isinstance(json.loads(x), str)
                         and json.loads(x).lower() in words})
            if ws:
                paths[p] = ws[:12]
    out[key] = {"n_requests": len(reqs), "n_varying": len(varying), "single_words_held": words[:40],
                "paths_contributing_words": paths}
dump(OUT / "vv_word_probe.json", out)
print(json.dumps(out, indent=1)[:4000])

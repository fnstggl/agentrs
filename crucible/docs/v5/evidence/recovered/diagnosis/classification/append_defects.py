"""Append the C6-REC records to docs/v5/DEFECTS.md in the register's own rendering (qa.render_defects format)."""
import json, re, sys
sys.path.insert(0, "/workspace/crucible6-work/tmp-a/build")
from defects_new import DEFECTS
p = sys.argv[1]
text = open(p, encoding="utf-8").read()
existing = {json.loads(b)["id"] for b in re.findall(r"```json\n(.*?)```", text, re.S)}
out = []
for d in DEFECTS:
    assert d["id"] not in existing, d["id"]
    out += [f"### {d['id']} ({d['severity']}, {d['status']}): {d['summary'][:110]}", "",
            "```json", json.dumps(d, indent=1, sort_keys=True), "```", ""]
text = text.rstrip() + "\n\n" + "\n".join(out).rstrip() + "\n"
open(p, "w", encoding="utf-8").write(text)
print("appended", len(DEFECTS))

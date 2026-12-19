"""Exploratory (amendment 5): which banking_l2 SERVING tasks (W0, W1) are governed by a source rule FORM: the documents
get them wrong and the documents with the TARGET-true electronics limit / corridor scope get them right. Writes
RUNS/serving_form_tasks.json {task_id: "form" | "other_hidden" | "general"}."""
import json
from pathlib import Path

from servelearnbench.scenarios import get_bundle
import servelearnbench.domains.banking.l2.rules as R2
import servelearnbench.domains.banking.l2.world as W2

b = get_bundle("banking_l2")
d = b["data"]
out = {}
for t in b["serving"]:
    w = t.z["window"]
    if w > 1:
        continue
    tr = R2.truth(w)
    fs = dict(R2.DOCS_STATE, A_T1_electronics_limit=tr["A_T1_electronics_limit"], A_R1_corridor_scope=tr["A_R1_corridor_scope"])
    vt, vd, vf = W2.verdict_under(t, tr, d), W2.verdict_under(t, R2.DOCS_STATE, d), W2.verdict_under(t, fs, d)
    out[t.task_id] = "general" if vd == vt else ("form" if vf == vt else "other_hidden")
Path("/home/user/swm_ext/slbx_runs/serving_form_tasks.json").write_text(json.dumps(out))
import collections
print(collections.Counter(out.values()))

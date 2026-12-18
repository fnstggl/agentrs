"""Amendment 5, free: the R+ class on banking_l2 W0/W1 test tasks -- tasks that the SOURCE's rule FORMS fix only when
instantiated with the TARGET's parameter values (electronics limit, corridor category), while both the target
documents and the source's own values get them wrong. Uses overlap.py's classes plus the target engine
(verdict_under) with the documents' state overridden by the target-true electronics limit and corridor scope.
Writes RUNS/overlap_tasks_forms.json and prints counts."""
from __future__ import annotations

import collections
import json
from pathlib import Path

RUNS = Path("/home/user/swm_ext/slbx_runs")


def main() -> None:
    from servelearnbench.scenarios import get_bundle
    import servelearnbench.domains.banking.l2.rules as R2
    import servelearnbench.domains.banking.l2.world as W2
    b2 = get_bundle("banking_l2")
    d2 = b2["data"]
    cls = json.loads((RUNS / "overlap_tasks.json").read_text())
    out, cnt = {}, collections.Counter()
    for w in (0, 1):
        tr = R2.truth(w)
        form_state = dict(R2.DOCS_STATE, A_T1_electronics_limit=tr["A_T1_electronics_limit"],
                          A_R1_corridor_scope=tr["A_R1_corridor_scope"])
        for t in b2["test_set"](w):
            vt = W2.verdict_under(t, tr, d2)
            vf = W2.verdict_under(t, form_state, d2)
            c = dict(cls[t.task_id])
            rplus = c["class"] == "P0" and vf == vt and not c["docs_right"] and not c["src_right"]
            c["form_right"] = vf == vt
            c["class_forms"] = "R+" if rplus else c["class"]
            out[t.task_id] = c
            cnt[(w, c["class_forms"])] += 1
    (RUNS / "overlap_tasks_forms.json").write_text(json.dumps(out))
    print(dict(sorted(cnt.items())))


if __name__ == "__main__":
    main()

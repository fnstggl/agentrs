# Run from dni/teams/G:  taskset -c 103 /workspace/venvs/clr/bin/python analysis/r3_tree_probe.py
# J's R3 inducer executed directly ("H-direct") on the exploring actor's records: named vs positional number features, depth.
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from demo.memory_arms import features, verified
from policydesk.gate import build
from policydesk.testsets import grade
from sklearn.feature_extraction import DictVectorizer
from sklearn.tree import DecisionTreeClassifier
recs = [json.loads(x) for x in open("runs/w0/env_explore/records.jsonl")]
solved = [r for r in recs if r["solved"]]
w, st, tests = build(0)
for pos in (False, True):
    for depth, leaf in ((6, 3), (10, 2), (16, 1)):
        dv = DictVectorizer(sparse=False); A = dv.fit_transform([features(r["prompt"], pos) for r in solved])
        t = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=0).fit(A, [verified(r) for r in solved])
        out = {}
        for fam in ["TA", "TB", "TC", "X2", "X4", "F"]:
            its = [it for it in tests if it["family"] == fam]
            pr = t.predict(dv.transform([features(it["prompt"], pos) for it in its]))
            out[fam] = round(sum(grade(w, it, p, st)["correct"] for it, p in zip(its, pr)) / len(its), 2)
        print("positional" if pos else "named", depth, leaf, "leaves", t.get_n_leaves(), out)

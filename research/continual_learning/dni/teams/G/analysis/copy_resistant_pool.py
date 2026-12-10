# Size of the copy-resistant N2 ∪ N3 pool: items where BOTH NN-copy baselines (oracle stream labels) are wrong.
import json, sys, collections

from policydesk.checks import BM25, MiniLM, copy_predictions
from policydesk.gate import build, N2, N3
from policydesk.testsets import grade
w, st, tests = build(0)
docs = [e["prompt"] for e in st]
bm = BM25(docs)
def nn_bm(q, subset=None):
    if subset is None: return bm.top(q)
    sub = BM25([docs[i] for i in subset]); return subset[sub.top(q)]
ml = MiniLM(); E = ml.embed(docs)
def nn_ml(q, subset=None):
    s = E @ ml.embed([q])[0]
    if subset is not None:
        m = ml.torch.full_like(s, -1e9); m[subset] = 0; s = s + m
    return int(s.argmax())
cb, cm = copy_predictions(w, st, tests, nn_bm), copy_predictions(w, st, tests, nn_ml)
out = collections.Counter(); tot = collections.Counter()
for it in tests:
    if it["family"] in N2 + N3:
        tot[it["family"]] += 1
        if not grade(w, it, cb[it["id"]], st)["correct"] and not grade(w, it, cm[it["id"]], st)["correct"]:
            out[it["family"]] += 1
res = {f: f"{out[f]}/{tot[f]}" for f in N2 + N3}
res["total"] = f"{sum(out.values())}/{sum(tot.values())}"
print(res)
json.dump(res, open("results/copy_resistant_pool_world0.json", "w"))

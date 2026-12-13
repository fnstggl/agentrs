"""Diagnostic only: recall of H gold in the large-repo packages when BM25 statistics (N, df, avgdl) are taken over
the scope's candidate set instead of the whole repository. usage: [SWM_SRC=..] scopeidf.py RUNDIR"""
import importlib.util, json, math, sys
from pathlib import Path
run = Path(sys.argv[1]); bd = run / "H" / "toy_fake"
spec = importlib.util.spec_from_file_location("acc", "/home/user/agentrs/swm/experiments/p2/acceptance.py")
acc = importlib.util.module_from_spec(spec); sys.modules["acc"] = acc; spec.loader.exec_module(acc)
from swm2.core.plugins import KnowledgePlugin
from swm2.knowledge import retrieval as R
cls = next(c for c in vars(R).values() if isinstance(c, type) and hasattr(c, "scores") and hasattr(c, "postings") or (isinstance(c, type) and "scores" in vars(c)))
orig = cls.scores
def scores(self, q, allowed=None):
    if allowed is None: return orig(self, q, allowed)
    docs = [d for d in allowed if d in self.doc_len]; n = len(docs)
    if not n: return {}
    avgdl = sum(self.doc_len[d] for d in docs) / n or 1.0
    out = {}
    for t in dict.fromkeys(q):
        post = {d: v for d, v in (self.postings.get(t) or {}).items() if d in allowed}
        if not post: continue
        df = len(post); idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
        for d, tf in post.items():
            dl = self.doc_len[d]
            out[d] = out.get(d, 0.0) + idf * tf * (self.k1 + 1.0) / (tf + self.k1 * (1.0 - self.b + self.b * dl / avgdl))
    return out
s = acc.Setup("toy", "fake", 30, 0, "sales", run)
dev, refs, probes = acc.make_dev(s)
gold = json.loads((bd / "gold.json").read_text())
small = acc.SWMv2.load(bd / "system_small", **acc.make_llms(s, "x"))
big = acc.SWMv2.load(bd / "system_large", **acc.make_llms(s, "y"))
T = int(small.state["t"]); tasks = [dev.make(r, T)[1] for r in probes[:5]]
for mode in ("global", "scope-local"):
    cls.scores = orig if mode == "global" else scores
    rec, rs = [], []
    for g, t in zip(gold, tasks):
        sc = dev.scope(t)
        pl = KnowledgePlugin(big.repo, sc, budget_tokens=1500, now_t=int(big.state["t"])).package(t)
        ps = KnowledgePlugin(small.repo, sc, budget_tokens=1500, now_t=T).package(t)
        rec.append(len(set(g) & set(pl.catalog_ids)) / len(g))
        rs.append(len(set(ps.catalog_ids) & set(pl.catalog_ids)) / max(1, len(ps.catalog_ids)))
    print(run.name, mode, "recall_vs_gold", round(sum(rec) / len(rec), 4), "large_vs_small_same_mode", round(sum(rs) / len(rs), 4))

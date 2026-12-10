"""Rebuild the H probe packages from a finished H bundle (small and large repo) and show what displaced gold.
usage: [SWM_SRC=...] pk.py RUNDIR"""
import importlib.util, json, sys
from collections import Counter
from pathlib import Path
run = Path(sys.argv[1]); bd = run / "H" / "toy_fake"
spec = importlib.util.spec_from_file_location("acc", "/home/user/agentrs/swm/experiments/p2/acceptance.py")
acc = importlib.util.module_from_spec(spec); sys.modules["acc"] = acc; spec.loader.exec_module(acc)
acc.ARGS = type("A", (), {"from_root": "", "out": str(run)})()
from swm2.core.plugins import KnowledgePlugin
s = acc.Setup("toy", "fake", 30, 0, "sales", run)
dev, refs, probes = acc.make_dev(s)
gold = json.loads((bd / "gold.json").read_text())
small = acc.SWMv2.load(bd / "system_small", **acc.make_llms(s, "x"))
big = acc.SWMv2.load(bd / "system_large", **acc.make_llms(s, "y"))
T = int(small.state["t"])
tasks = [dev.make(r, T)[1] for r in probes[:5]]
def kind(sw, i):
    e = sw.repo.view.peek(i)
    if e is None: return "?"
    auth = getattr(e, "author", "") or ""
    return ("SYN:" if i not in small.repo.view.ids() else "") + e.kind
tot = Counter()
for j, t in enumerate(tasks):
    sc = dev.scope(t)
    ps = KnowledgePlugin(small.repo, sc, budget_tokens=1500, now_t=T).package(t)
    pl = KnowledgePlugin(big.repo, sc, budget_tokens=1500, now_t=int(big.state["t"])).package(t)
    g = gold[j]
    miss = [i for i in g if i not in pl.catalog_ids]
    print(f"probe {j} scope={sc} small_cat={len(ps.catalog_ids)} large_cat={len(pl.catalog_ids)} tokens={pl.tokens} "
          f"brief_chars={len(pl.sections["brief"])} "
          f"open={len(pl.question_ids)} gold={len(g)} missing={len(miss)}")
    kinds_large = Counter(kind(big, i) for i in pl.catalog_ids)
    print("   large catalog kinds:", dict(kinds_large))
    print("   small catalog kinds:", dict(Counter(kind(small, i) for i in ps.catalog_ids)))
    # rank of gold in the large ordering: where would the missing ones have been?
    hits = big.repo.view.search(t.instruction[:2000], scope=sc, kinds=None or __import__('swm2.knowledge.serving', fromlist=['CATALOG_KINDS']).CATALOG_KINDS, k=400)
    order = [h.id for h in hits]
    for i in miss:
        e = big.repo.view.peek(i)
        r = order.index(i) if i in order else None
        print(f"   MISS {i} kind={e.kind} status={e.status} rank_in_search={r} brief={e.brief[:70]!r}")
    # who is ahead in the large catalog that is not in gold
    ahead = [i for i in pl.catalog_ids if i not in g]
    print("   non-gold in large catalog:", dict(Counter(kind(big, i) for i in ahead)))
    for i in ahead: e = big.repo.view.peek(i); print(f"      +{pl.catalog_ids.index(i):2d} {i} {e.status} src={e.provenance.get('source') if isinstance(getattr(e,'provenance',None),dict) else ''}")
    tot.update(kind(big, i) for i in ahead)
print("total non-gold displacing:", dict(tot))

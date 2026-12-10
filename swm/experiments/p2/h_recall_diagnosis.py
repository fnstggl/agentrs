"""H recall diagnosis from the live H artefacts (no LLM calls, no retrieval-code change; snapshot dd21e40 code).

Run in the AB venv with PYTHONPATH=<snapshot>/src; D = clones of the H knowledge bundles; S_sales.json = the shuffled
sales dev list (random.Random(0)). Modes: (none) per-miss table, displacement, attribution, residual.
"""
import json, sys
from collections import Counter
from pathlib import Path

D = Path("/tmp/claude-0/s/037109926040/scratchpad/hdiag")
ACC = Path("/home/user/agentrs/swm/results/p2_dev/acceptance")
from swm2.envs.ab import ABDev
from swm2.knowledge import Repository
from swm2.knowledge.serving import CATALOG_KINDS, _fit_lines, approx_tokens  # noqa
from swm2.knowledge import serving

S = json.load(open("/tmp/claude-0/s/037109926040/scratchpad/S_sales.json"))
recall_refs = S[55:60]
T = 52
SMALL_SHA, LARGE_SHA = "73f8f3279156a774c724fe7d1f3ff752d6fd46b4", "4cfa1f55cdbe2af16002f7d43abb9e7469295625"
gold = json.load(open(ACC / "H/ab_live/gold.json"))
dev = ABDev(recall_refs)
tasks = [dev.make(r, T)[1] for r in recall_refs]
scope = dev.scope(tasks[0])
small = Repository.open(D / "small").view_at(SMALL_SHA)
large = Repository.open(D / "large").view_at(LARGE_SHA)
small_ids, large_ids = set(small.ids()), set(large.ids())
distractors = large_ids - small_ids


def pkg(view, t):
    return view.package(task=str(t.instruction)[:2000], scope=scope, budget_tokens=1500, now_t=T)


def catalog_trace(view, t):
    """Replicates build_package's catalog candidate list (search top-60 then recall fill) for ranks."""
    hits, seen = [], set()
    task = str(t.instruction)[:2000]
    for h in view.search(task, scope=scope, kinds=CATALOG_KINDS, k=60):
        hits.append(("search", h)); seen.add(h.id)
    if len(hits) < 60:
        for h in view.recall(scope, kinds=CATALOG_KINDS, k=240):
            if h.id not in seen:
                hits.append(("recall", h)); seen.add(h.id)
            if len(hits) >= 60:
                break
    full = view.search(task, scope=scope, kinds=CATALOG_KINDS, k=10 ** 6)
    return hits, full


out = {"recall_refs": recall_refs, "scope": scope, "now_t": T, "small_sha": SMALL_SHA, "large_sha": LARGE_SHA,
       "n_small": len(small_ids), "n_large": len(large_ids), "n_distractors": len(distractors), "probes": []}
for ref, t, g in zip(recall_refs, tasks, gold):
    ps, pl = pkg(small, t), pkg(large, t)
    gold_re = [i for i in ps.catalog_ids if small.peek(i) and small.peek(i).kind != "episode"]
    hits_l, full_l = catalog_trace(large, t)
    hits_s, full_s = catalog_trace(small, t)
    rank_l = {h.id: n for n, h in enumerate(full_l)}
    rank_s = {h.id: n for n, h in enumerate(full_s)}
    cand_l = [h.id for _, h in hits_l]
    served_l = list(pl.catalog_ids)
    in_scope_l = large.in_scope_ids(scope)
    missed = [i for i in g if i not in served_l]
    rows = []
    for i in missed:
        e = large.peek(i)
        r = {"id": i, "kind": e.kind if e else None, "brief": (e.brief[:120] if e else None),
             "scope": e.scope.label() if e else None, "in_scope": i in in_scope_l,
             "lex_indexed": i in large.index.scores(__import__("swm2.knowledge.view", fromlist=["tokenize"]).tokenize(str(t.instruction)[:2000]), None),
             "small_search_rank": rank_s.get(i), "large_search_rank": rank_l.get(i),
             "small_cand_pos": next((n for n, (_, h) in enumerate(hits_s) if h.id == i), None),
             "large_cand_pos": cand_l.index(i) if i in cand_l else None,
             "large_cand_source": next((s for s, h in hits_l if h.id == i), None)}
        # what is ranked above it in the large search, and among the served catalog lines
        above = [h.id for h in full_l[: rank_l[i]]] if i in rank_l else [h.id for h in full_l]
        r["above_total"] = len(above)
        r["above_distractors"] = sum(1 for x in above if x in distractors)
        r["above_same_env"] = sum(1 for x in above if x not in distractors)
        served_above = [x for x in served_l if (rank_l.get(x, 10 ** 9) < rank_l.get(i, 10 ** 9))]
        r["served_above_distractors"] = sum(1 for x in served_above if x in distractors)
        r["served_above_same_env"] = sum(1 for x in served_above if x not in distractors)
        if not r["in_scope"]:
            why = "wrong scope"
        elif i in cand_l:
            why = "cut by token budget (in the 60 catalog candidates, past the last line that fit)"
        elif i not in rank_l:
            why = "not retrieved by search (no lexical match) and not reached by the recall fill"
        else:
            why = "outranked (not in the top-60 catalog candidates)"
        r["why"] = why
        rows.append(r)
    out["probes"].append({
        "ref": ref, "gold": g, "gold_recomputed_equal": gold_re == g,
        "recall_recomputed": round(len(set(g) & set(served_l)) / len(g), 4),
        "small": {"catalog": len(ps.catalog_ids), "questions": len(ps.question_ids), "briefings": ps.briefing_scopes,
                  "tokens": ps.tokens, "omitted": ps.omitted},
        "large": {"catalog": len(served_l), "catalog_distractors": sum(1 for x in served_l if x in distractors),
                  "questions": len(pl.question_ids), "question_distractors": sum(1 for x in pl.question_ids if x in distractors),
                  "briefings": pl.briefing_scopes, "tokens": pl.tokens, "omitted": pl.omitted,
                  "search_hits_in_scope": len(full_l), "search_hits_distractors": sum(1 for h in full_l if h.id in distractors),
                  "cand_from_search": sum(1 for s, _ in hits_l if s == "search")},
        "missed": rows})
summ = Counter(r["why"] for p in out["probes"] for r in p["missed"])
out["summary"] = {"missed": sum(len(p["missed"]) for p in out["probes"]), "gold": sum(len(p["gold"]) for p in out["probes"]),
                  "by_reason": dict(summ), "mean_recall_recomputed": round(sum(p["recall_recomputed"] for p in out["probes"]) / 5, 4)}
print(json.dumps(out, indent=1, default=str))


def displacement():
    rows = []
    for ref, t, g in zip(recall_refs, tasks, gold):
        ps, pl = pkg(small, t), pkg(large, t)
        new = [i for i in pl.catalog_ids if i not in ps.catalog_ids]
        lost = [i for i in ps.catalog_ids if i not in pl.catalog_ids]
        rows.append({"ref": ref, "small_catalog": [(i, small.peek(i).kind) for i in ps.catalog_ids],
                     "large_catalog": [(i, large.peek(i).kind, i in distractors) for i in pl.catalog_ids],
                     "new_in_large": [(i, large.peek(i).kind) for i in new], "lost": [(i, small.peek(i).kind) for i in lost]})
    return rows


if len(sys.argv) > 1 and sys.argv[1] == "displacement":
    print(json.dumps(displacement(), indent=1))


def attribution():
    """Counterfactual corpus statistics for the large view's BM25 (in-process patch of this diagnostic only)."""
    import math
    import types
    L, Sm = large.index, small.index

    def make(df_from, avgdl_from):
        def scores(self, query_tokens, allowed=None):
            n = len(df_from.doc_terms)
            avgdl = avgdl_from.total_len / len(avgdl_from.doc_terms)
            out = {}
            for t in dict.fromkeys(query_tokens):
                post = self.postings.get(t)
                if not post:
                    continue
                df = len(df_from.postings.get(t, {})) or 1
                idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
                for d, tf in post.items():
                    if allowed is not None and d not in allowed:
                        continue
                    dl = self.doc_len[d]
                    out[d] = out.get(d, 0.0) + idf * tf * (self.k1 + 1.0) / (tf + self.k1 * (1.0 - self.b + self.b * dl / avgdl))
            return out
        return scores

    res = {}
    orig = L.scores
    for name, (dff, avf) in {"actual_large": (L, L), "small_idf_large_avgdl": (Sm, L),
                             "large_idf_small_avgdl": (L, Sm), "small_stats": (Sm, Sm)}.items():
        L.scores = types.MethodType(make(dff, avf), L)
        rec = []
        for t, g in zip(tasks, gold):
            pl = pkg(large, t)
            rec.append(round(len(set(g) & set(pl.catalog_ids)) / len(g), 4))
        res[name] = {"recall": rec, "mean": round(sum(rec) / len(rec), 4)}
    L.scores = orig
    res["avgdl"] = {"small": round(Sm.total_len / len(Sm.doc_terms), 2), "large": round(L.total_len / len(L.doc_terms), 2)}
    res["n_docs"] = {"small": len(Sm.doc_terms), "large": len(L.doc_terms)}
    return res


if len(sys.argv) > 1 and sys.argv[1] == "attribution":
    print("ATTR" + json.dumps(attribution()))


def residual():
    import math, types
    L, Sm = large.index, small.index
    def scores(self, query_tokens, allowed=None):
        n = len(Sm.doc_terms); avgdl = Sm.total_len / n; out = {}
        for t in dict.fromkeys(query_tokens):
            post = self.postings.get(t)
            if not post:
                continue
            df = len(Sm.postings.get(t, {})) or 1
            idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            for d, tf in post.items():
                if allowed is not None and d not in allowed:
                    continue
                dl = self.doc_len[d]
                out[d] = out.get(d, 0.0) + idf * tf * (self.k1 + 1.0) / (tf + self.k1 * (1.0 - self.b + self.b * dl / avgdl))
        return out
    L.scores = types.MethodType(scores, L)
    t, g = tasks[0], gold[0]
    pl = pkg(large, t)
    ins = large.in_scope_ids(scope) & distractors
    return {"served": [(i, i in distractors, large.peek(i).scope.label()) for i in pl.catalog_ids],
            "missed": [i for i in g if i not in pl.catalog_ids],
            "in_scope_distractors": sorted((i, large.peek(i).scope.label()) for i in ins)[:10], "n_in_scope_distractors": len(ins)}


if len(sys.argv) > 1 and sys.argv[1] == "residual":
    print("RES" + json.dumps(residual()))

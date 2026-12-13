"""CPU scale benchmark of HippoRAG 2 indexing/retrieval with no LLM calls.

Synthetic "policy rule" passages with templated triples (stand-in for OpenIE), real MiniLM embeddings on CPU,
recognition-memory filter replaced by identity top-k (the paper's "w/o filter" setting).
Measures: full index time, incremental add of 10 docs, delete of 10 docs, per-query retrieval latency split
(embedding, fact scoring, PPR), and compares top-5 overlap with plain dense passage retrieval (DPR).
"""
import json
import logging
import os
import random
import sys
import time

import numpy as np

from hipporag import HippoRAG
from hipporag.utils.misc_utils import NerRawOutput, TripleRawOutput

N = int(sys.argv[1]); RUN_DIR = sys.argv[2]
logging.basicConfig(level=logging.WARNING)
random.seed(0)

ENT = [f"{k} {i}" for k in ("vendor", "customer", "invoice type", "region", "product line") for i in range(max(5, N // 20))]
ACT = ["refund", "approve", "escalate", "ship", "cancel", "discount", "audit", "close ticket"]
ROLE = ["manager", "finance team", "legal", "support lead", "regional director"]


def make_doc(i):
    e1, e2 = random.sample(ENT, 2); a = random.choice(ACT); r = random.choice(ROLE); amt = random.choice([100, 500, 1000, 5000])
    text = f"Rule {i}: to {a} for {e1} in {e2}, get approval from the {r} when the amount exceeds {amt} dollars."
    triples = [[f"{a} for {e1}", "requires approval from", r], [f"{a} for {e1}", "applies in", e2], [f"{a} for {e1}", "threshold", f"{amt} dollars"]]
    return text, triples


DOCS = {}
for i in range(N + 10):
    t, tr = make_doc(i); DOCS[t] = tr
texts = list(DOCS)


class SynthOpenIE:
    def batch_openie(self, rows):
        ner, tri = {}, {}
        for cid, row in rows.items():
            tr = DOCS[row["content"]]
            ner[cid] = NerRawOutput(cid, "", sorted({x for t in tr for x in (t[0], t[2])}), {})
            tri[cid] = TripleRawOutput(cid, "", tr, {})
        return ner, tri


def identity_filter(query, candidate_items, candidate_indices, len_after_rerank=None):
    return candidate_indices[:len_after_rerank], candidate_items[:len_after_rerank], {}


def make():
    rag = HippoRAG(save_dir=RUN_DIR, llm_model_name="deepseek-flash", llm_base_url="https://api.deepseek.com",
                   llm_api_key_env="DEEPSEEK_API_KEY", embedding_model_name="Transformers/sentence-transformers/all-MiniLM-L6-v2")
    rag.openie = SynthOpenIE(); rag.rerank_filter = identity_filter
    return rag


out = {"N": N}
rag = make()
t = time.time(); rag.index(texts[:N]); out["index_full_s"] = round(time.time() - t, 2)
out["graph"] = rag.get_graph_info()
t = time.time(); rag.index(texts[N:N + 10]); out["index_incremental_10_s"] = round(time.time() - t, 2)
t = time.time(); rag.prepare_retrieval_objects(); out["prepare_retrieval_s"] = round(time.time() - t, 3)

queries = [f"Who must approve a {random.choice(ACT)} for {random.choice(ENT)}?" for _ in range(50)]
t = time.time(); rag.get_query_embeddings(queries); out["query_embed_ms_per_q"] = round((time.time() - t) * 1000 / len(queries), 2)
lat, ppr, overlap = [], [], []
for q in queries:
    t = time.time()
    s = rag.get_fact_scores(q); idx, facts, _ = rag.rerank_facts(q, s)
    p0 = rag.ppr_time
    ids, sc = rag.graph_search_with_fact_entities(q, rag.global_config.linking_top_k, s, facts, idx, rag.global_config.passage_node_weight)
    ppr.append(rag.ppr_time - p0); lat.append(time.time() - t)
    dpr_ids, _ = rag.dense_passage_retrieval(q)
    overlap.append(len(set(ids[:5].tolist()) & set(dpr_ids[:5].tolist())) / 5)
out["retrieve_ms_p50"] = round(1000 * float(np.median(lat)), 2); out["retrieve_ms_p95"] = round(1000 * float(np.percentile(lat, 95)), 2)
out["ppr_ms_p50"] = round(1000 * float(np.median(ppr)), 2)
out["top5_overlap_with_dpr"] = round(float(np.mean(overlap)), 3)
t = time.time(); rag.delete(texts[N:N + 10]); out["delete_10_s"] = round(time.time() - t, 2)
out["disk_bytes"] = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(RUN_DIR) for f in fs)
rag.close()
print(json.dumps(out))

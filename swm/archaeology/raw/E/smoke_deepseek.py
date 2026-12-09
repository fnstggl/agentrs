"""HippoRAG 2 smoke test: DeepSeek (OpenAI-compatible) for OpenIE/filter/QA, MiniLM on CPU for embeddings.

Phase A: index 9 sample docs, rag_qa 3 queries (with gold docs/answers).
Phase B: reload from disk, incrementally index 4 extra docs + 1 contradicting doc, retrieve, delete, retrieve.
Records every LLM call (kind, tokens, cache hit, latency) to calls.jsonl in the run dir.
"""
import json
import logging
import os
import sys
import time

from hipporag import HippoRAG
from hipporag.utils.config_utils import BaseConfig
from hipporag.utils.sample_data import ANSWERS, DOCS, EXTRA_DOCS, GOLD_DOCS, QUERIES

RUN_DIR = sys.argv[1]
os.makedirs(RUN_DIR, exist_ok=True)
logging.basicConfig(level=logging.INFO, filename=os.path.join(RUN_DIR, "hipporag.log"), filemode="a",
                    format="%(asctime)s %(name)s %(levelname)s %(message)s")
CALLS = open(os.path.join(RUN_DIR, "calls.jsonl"), "a")
PHASE = {"name": None}
RAW = open(os.path.join(RUN_DIR, "raw_usage.jsonl"), "a")

KW = dict(save_dir=os.path.join(RUN_DIR, "store"),
          llm_model_name="deepseek-flash",
          llm_base_url="https://api.deepseek.com",
          llm_api_key_env="DEEPSEEK_API_KEY",
          embedding_model_name="Transformers/sentence-transformers/all-MiniLM-L6-v2")


def mkcfg():
    rf = os.environ.get("RF")
    return BaseConfig(response_format={"type": rf} if rf else None)


def kind_of(messages):
    sys_msg = messages[0]["content"] if messages else ""
    if sys_msg.startswith("Your task is to extract named entities"):
        return "ner"
    if sys_msg.startswith("Your task is to construct an RDF"):
        return "triples"
    if sys_msg.startswith("Your input fields are"):
        return "recognition_filter"
    return "qa"


def instrument(rag):
    orig = rag.llm_model.infer

    def infer(messages, **kwargs):
        t = time.time()
        kind = kind_of(messages)
        # Shim 2: DSPyFilter hard-codes max_new_tokens=512 (rerank.py); reasoning tokens exhaust it.
        if os.environ.get("SHIMS") and kind == "recognition_filter":
            kwargs["max_new_tokens"] = 4096
        # Shim 3: QA uses config max_new_tokens=2048; one DeepSeek QA call returned empty content.
        if os.environ.get("SHIMS") and kind == "qa":
            kwargs["max_new_tokens"] = 8192
        msg, meta, hit = orig(messages=messages, **kwargs)
        # Shim 1: DeepSeek sometimes answers {"entities": [...]} instead of {"named_entities": [...]}.
        if os.environ.get("SHIMS") and kind == "ner" and '"named_entities"' not in msg and '"entities"' in msg:
            msg = msg.replace('"entities"', '"named_entities"', 1)
            meta = dict(meta, shim="ner_key_renamed")
        rec = {"phase": PHASE["name"], "kind": kind, "shim": meta.get("shim"), "cache_hit": hit, "latency_s": round(time.time() - t, 3),
               **{k: meta.get(k) for k in ("prompt_tokens", "completion_tokens", "cached_tokens", "reasoning_tokens", "finish_reason", "model")},
               "response_head": msg[:300]}
        CALLS.write(json.dumps(rec) + "\n"); CALLS.flush()
        return msg, meta, hit

    rag.llm_model.infer = infer
    rag.rerank_filter.llm_infer_fn = infer

    # Raw billing capture: every HTTP completion, including ones HippoRAG later rejects.
    comp = rag.llm_model.openai_client.chat.completions
    orig_create = comp.create

    def create(**params):
        resp = orig_create(**params)
        u = resp.usage
        ch = resp.choices[0] if resp.choices else None
        RAW.write(json.dumps({"phase": PHASE["name"], "kind": kind_of(params.get("messages", [])),
                              "max_tokens": params.get("max_tokens"), "prompt_tokens": getattr(u, "prompt_tokens", None),
                              "completion_tokens": getattr(u, "completion_tokens", None),
                              "cached_tokens": getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", None),
                              "finish_reason": getattr(ch, "finish_reason", None),
                              "content_len": len((ch.message.content or "")) if ch else None}) + "\n"); RAW.flush()
        return resp

    comp.create = create
    return rag


def show(results, label):
    out = []
    for r in results:
        out.append({"q": r.question, "top3": r.docs[:3], "scores": [round(float(s), 4) for s in r.doc_scores[:3]],
                    "graph_seeds": [list(s) for s in (r.graph_seeds or [])], "answer": r.answer})
    print(label, json.dumps(out, indent=1))


t0 = time.time()
PHASE["name"] = "A_index"
with instrument(HippoRAG(global_config=mkcfg(), **KW)) as rag:
    t = time.time(); rag.index(docs=DOCS); print("A index s", round(time.time() - t, 2))
    print("graph info", rag.get_graph_info())
    PHASE["name"] = "A_qa"
    t = time.time()
    sols, _, _, rec, qa = rag.rag_qa(queries=QUERIES, gold_docs=GOLD_DOCS, gold_answers=ANSWERS)
    print("A rag_qa s", round(time.time() - t, 2), "recall", {k: v for k, v in rec.items() if k in ("Recall@1", "Recall@2", "Recall@5")}, "qa", qa)
    print("ppr_time", rag.ppr_time, "rerank_time", rag.rerank_time)
    show(sols, "A results")

PHASE["name"] = "B_index"
CONTRA = ["Erik Hort's birthplace is Springfield, not Montebello; earlier records were wrong."]
with instrument(HippoRAG(global_config=mkcfg(), **KW)) as rag:
    t = time.time(); rag.index(docs=EXTRA_DOCS + CONTRA); print("B incremental index s", round(time.time() - t, 2))
    print("graph info", rag.get_graph_info())
    PHASE["name"] = "B_retrieve"
    t = time.time(); res = rag.retrieve(["Where was Erik Hort born?", "What county is Erik Hort's birthplace a part of?"], num_to_retrieve=5)
    print("B retrieve s", round(time.time() - t, 2)); show(res, "B results")
    PHASE["name"] = "B_delete"
    t = time.time(); rag.delete(EXTRA_DOCS + CONTRA); print("B delete s", round(time.time() - t, 2))
    print("graph info after delete", rag.get_graph_info())
    PHASE["name"] = "B_retrieve2"
    res = rag.retrieve(["Where was Erik Hort born?"], num_to_retrieve=3); show(res, "B after delete")
print("total wall s", round(time.time() - t0, 2))

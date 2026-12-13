# Team E: memory, knowledge and compression. Source audit of HippoRAG / HippoRAG 2 and related OSU-NLP work

Date: 2026-12-09. Author: Team E (archaeology agent).
Evidence labels used throughout: **[code]** verified by reading source at the pinned commit, **[ran]** verified by running it
here, **[paper]** claimed in the paper (not re-checked), **[inf]** my inference.

| repo | URL | commit (HEAD) | commit date | licence |
|---|---|---|---|---|
| HippoRAG (main = HippoRAG 2, pkg `hipporag` 2.0.0a5) | https://github.com/OSU-NLP-Group/HippoRAG | `d5c8329422e0a0b834a15874545cb6a74b4f9b26` | 2026-10-06 | MIT (`LICENSE`, "Copyright (c) 2025 OSU Natural Language Processing") |
| HippoRAG `legacy` branch = HippoRAG 1 (tag `v1.0.0`) | same | `b144c46df14cabe5f5822d8caded4bec5f709461` | 2025-02-25 | MIT (2024) |
| other branches | `develop` `781608b` (2025-06-16), `backup-main` `e455c5d` (2025-03-27) | older than main, not audited further | | |
| LLM-Knowledge-Conflict (README only) | https://github.com/OSU-NLP-Group/LLM-Knowledge-Conflict | not cloned | | Apache-2.0 (per repo page) |

Local clone: `/home/user/swm_ext/HippoRAG` (all branches fetched). Venv: `/home/user/swm_ext/venvs/hipporag` (Python 3.11, CPU torch).
All line numbers below refer to `src/hipporag/...` at `d5c8329` unless stated.
Small artefacts (scripts I wrote, LLM call log, scale benchmark JSON): `/home/user/agentrs/swm/archaeology/raw/E/`.

---

## 1. Summary: what is reusable for our SWM learner

1. **HippoRAG 2 is a passage-retrieval index, not a knowledge base.** It stores (a) raw passages, (b) untyped
   `[subject, predicate, object]` string triples extracted by an LLM, (c) entity strings, and (d) an undirected weighted
   igraph whose entity–entity edges **do not carry the predicate**. It returns ranked passages (plus the "seed" triples
   that steered the graph search). It has **no consolidation, no contradiction detection, no versioning, no timestamps,
   no typed or executable knowledge**. Conflicting facts coexist and are both handed to the reader LLM. [code][ran]
2. **Incremental insert is real for the expensive parts**: OpenIE (2 LLM calls per passage) and embeddings run only
   for new content (content-hash keyed). The cheap parts are recomputed: entity-to-chunk maps are rebuilt over all
   chunks, every Parquet vector file is rewritten in full on each insert, the whole graph is re-pickled, and all vectors
   are reloaded into RAM before the next retrieval. **Deletion is source-aware and exact** (the graph returned to the
   pre-insert 24 nodes / 31 edges in my test). There is no update API. Update means delete the old text, then index the new text. [code][ran]
3. **It runs on CPU with an OpenAI-compatible LLM endpoint and a small local embedding model.** I used DeepSeek
   `deepseek-flash` + `sentence-transformers/all-MiniLM-L6-v2`. All 93 upstream unit tests pass on CPU. But with
   DeepSeek it is **fragile out of the box**: 2/9 NER calls failed to parse (the whole batch aborts), the hard-coded
   512-token budget of the recognition-memory filter is consumed by reasoning tokens (truncated JSON, then a silent
   fallback to plain dense retrieval), and one QA call returned empty content. Three small shims fixed all three (§2.12). [ran]
4. **Cost and latency.** Indexing costs about 728 input + 415 output tokens per short passage, about **$0.0007 per passage** at
   DeepSeek Flash peak list price. Paper-scale passages are about $0.0006–0.001. Each query adds one LLM call for the "recognition
   memory" filter (about 2.9k prompt tokens, mostly cacheable; $0.0004–0.0012; avg 2.0 s). Without that LLM call, retrieval on CPU
   takes **0.85 / 3.4 / 14.8 ms p50 at 300 / 1,000 / 3,000 items**, and PPR itself takes 0.3 / 1.4 / 8.3 ms. [ran]
   Total DeepSeek spend for this audit: **$0.0216 recorded + at most $0.0027 for one call whose usage the wrapper could not see =
   at most $0.024** (peak prices, 54 calls).
5. **Recommendation:** do **not** adopt HippoRAG as the SWM store. At SWM scale (hundreds to a few thousand atomic,
   typed items), its own ablations point to the fact-level dense matching (query-to-triple) as the main ingredient,
   not the graph or the LLM filter. Reuse three small ideas or functions instead: (i) dense retrieval over atomic facts or rules,
   (ii) PPR seeded by matched items, with a dense-score prior on the item nodes (`passage_node_weight` 0.05) and
   1/#sources node specificity, run on **our own typed graph** (environment map, entity/action types), and (iii) the
   source-aware edge provenance used for exact retraction. Consolidation, conflict resolution, versioning and
   scope/evidence fields must live in our symbolic layer (§4, §5).

---

## 2. HippoRAG (OSU-NLP-Group/HippoRAG)

### 2.1 Algorithm (HippoRAG 2, branch `main`)
Offline indexing per passage: LLM NER, then LLM triple extraction conditioned on the NER output. Passages, entities and
facts are each embedded into a separate vector store. The graph has entity nodes **and** passage nodes, with edges of
three kinds: fact (entity–entity, weight = number of supporting triple occurrences), passage (passage–entity, weight 1),
and synonym (entity–entity, cosine ≥ 0.8 via KNN). Online retrieval runs in four steps:
(1) embed the query and score it against **all fact embeddings** ("query-to-triple");
(2) take the top-5 facts and ask the LLM to keep the relevant ones ("recognition memory");
(3) seed PPR with the entities of the kept facts (score / #chunks the entity occurs in) plus all passage nodes weighted by
min-max-normalised dense passage score × 0.05;
(4) run PPR (damping 0.5) on the undirected weighted graph and rank passages by PPR mass.
If the filter keeps no facts, it falls back to plain dense passage retrieval. [code]

### 2.2 Entry points
- Library: `HippoRAG(...)` in `HippoRAG.py:51`; `index(docs)` `:499`; `delete(docs_to_delete)` `:595`;
  `retrieve(queries, num_to_retrieve)` `:704`; `rag_qa(queries)` `:892`; `retrieve_dpr` `:968` (dense-only baseline);
  `retrieve_ircot` / `answer_with_ircot` `:804`/`:859` (iterative). `StandardRAG.py` is a dense-only class.
- Reproduction: `main.py` + `reproduce/dataset/{musique,2wikimultihopqa,hotpotqa}{,_corpus}.json` (1,000 queries each;
  corpora of 11,656 / 6,119 / 9,811 passages).
- MCP server (new, 2026-10): `mcp_server.py` (`hipporag-mcp`, tools `retrieve`, `rag_qa`, `index`, `delete` by text or
  `source_id`, `index_stats`; `SERVER_INSTRUCTIONS` `:38`, `delete_documents` `:139`; single worker thread because
  "HippoRAG is not thread-safe", `HippoRAGService` `:192`). Claude Code plugin + skill:
  `plugins/hipporag/skills/hipporag-memory/SKILL.md`. It treats the index as "long-term memory" and documents that an update means
  `delete` source_id, then `index`.
- Config: single dataclass `utils/config_utils.py:15` `BaseConfig` (defaults: `llm_name="gpt-4o-mini"`,
  `embedding_model_name="nvidia/NV-Embed-v2"`, `linking_top_k=5`, `damping=0.5`, `passage_node_weight=0.05`,
  `synonymy_edge_topk=2047`, `synonymy_edge_sim_threshold=0.8`, `retrieval_top_k=200`, `qa_top_k=5`).

### 2.3 Knowledge extraction (OpenIE): trace
- `index()` `HippoRAG.py:499` → preprocess (default `TextPreprocessor`, one chunk per doc, no chunking,
  `preprocessing.py:15-27`) → **chunk embeddings inserted first** (`:531`) → `load_existing_openie` (`:1354`) returns
  chunks with no stored OpenIE (set difference on md5 chunk ids, `:1398`) → `OpenIE.batch_openie` (`information_extraction/openie_openai.py:186`).
- `batch_openie`: a thread pool (`openie_max_workers=8`) runs NER for all chunks (`ner` `:91`). **Any** NER parse failure
  raises `RuntimeError` for the whole batch (`:241-243`). Then triple extraction runs (`triple_extraction` `:132`; same
  all-or-nothing rule `:279-281`). Parsing: first JSON object containing the field (`_extract_json_list_field` `:29`), with a
  fallback to a bare JSON string list for NER (`:47-75`), and a truncated-JSON repair when `finish_reason=="length"`
  (`utils/llm_utils.py:111` `fix_broken_generated_json`). Triples must be exactly 3 strings (`filter_invalid_triples`
  `utils/llm_utils.py:183`; re-checked in `merge_openie_results` `HippoRAG.py:1453`).
- **Triple format**: `["Radio City", "located in", "India"]`. Normalisation for graph and fact keys is `text_processing`
  (`utils/misc_utils.py:91-97`): casefold, then non-alphanumerics replaced by spaces. Entities are subjects and objects only
  (`extract_entity_nodes` `misc_utils.py:122`). The NER list is used only to condition triple extraction. **No entity
  types, no relation schema, no qualifiers (time, negation, condition, confidence)**.

### 2.4 Prompts (paths + excerpts)
- NER: `prompts/templates/ner.py`. System prompt: *"Your task is to extract named entities from the given paragraph. Respond
  with a JSON list of entities."* One-shot (Radio City paragraph → `{"named_entities": [...]}`). The user turn is the bare
  passage with no instruction. This is the cause of the DeepSeek failure in which the model replied *"Correct — Erik Hort was born in
  Montebello"* (§2.12).
- Triples: `prompts/templates/triple_extraction.py`. System prompt: *"Your task is to construct an RDF (Resource Description Framework)
  graph from the given passages and named entity lists... Each triple should contain at least one, but preferably two, of
  the named entities... Clearly resolve pronouns..."* One-shot with 12 Radio City triples.
- Query NER (HippoRAG 1 style, unused by HippoRAG 2 retrieval): `prompts/templates/ner_query.py`.
- Recognition-memory filter: `prompts/filter_default_prompt.py` (a DSPy-optimised program serialized as a dict: about 10
  multi-hop demos plus the instruction *"...select up to 4 relevant facts from the provided candidate list... You must
  only use facts from the candidate list and not generate new facts."*). Wrapper `rerank.py:14` `DSPyFilter`
  (`max_new_tokens: 512` hard-coded at `rerank.py:36`; output mapped back to candidates by `difflib` closest match
  `:118`). An optional tuned file is `prompts/dspy_prompts/filter_llama3.3-70B-Instruct.json`.
- Embedding instructions: `prompts/linking.py` (`query_to_fact`, `query_to_passage`). These are ignored by
  sentence-transformers models (`query_instruction_mode="ignored"`, `embedding_model/base.py:239`).
- QA reader: `prompts/templates/rag_qa_musique.py`, used for any dataset without its own template. Passages are
  formatted as `"Wikipedia Title: {passage}"` (`HippoRAG.py:1145`). IRCoT prompts: `prompts/templates/ircot_*.py`.

### 2.5 Graph construction and incremental insertion: what is recomputed
Construction happens in `index()` `:560-591`: `add_fact_edges` `:1179`, `add_passage_edges` `:1230`, `add_synonymy_edges`
`:1278`, `augment_graph` → `add_new_nodes` `:1521` / `add_new_edges` `:1551` (merges typed contributions by logical
key without parallel edges; edge attributes `weight, edge_kind, fact_source_counts, synonym_score, passage_source,
source_key, target_key`), then `save_igraph` `:1679` (atomic pickle write under a file lock).

| step on `index(new_docs)` | incremental? | evidence |
|---|---|---|
| OpenIE LLM calls | **only new chunks** (md5 of text); results persisted in `openie_state.json`; every raw LLM response is also cached in SQLite | `:544-550`, `:1398`; `llm/openai_gpt.py:62-121` [code][ran: re-index was a no-op, 0.01 s] |
| chunk / entity / fact embeddings | **only new strings** encoded | `embedding_store.py:128-148` [code][ran] |
| Parquet vector files | **full rewrite** of each store file on every insert or delete | `_save_data` `embedding_store.py:179-205` [code] |
| fact-edge counts, entity→chunk map | rebuilt by iterating **all** chunks' stored triples (no LLM); edge counts added only for chunks not yet in the graph | `:563-583`, `:1208-1228` [code] |
| passage edges | new chunks only | `:1264-1274` [code] |
| synonymy edges | KNN of **new entities against all entities** (comment at `:1316`); old×old pairs are not recomputed | `:1301-1323` [code] |
| graph file | whole graph re-pickled | `:1679-1694` [code] |
| retrieval state | all embeddings reloaded into numpy arrays and all triples re-scanned on the next `retrieve` | `prepare_retrieval_objects` `:1750-1816` [code] |

Measured incremental cost without LLM (CPU, 1 OpenMP thread): adding 10 items to 300 / 1,000 / 3,000 took 0.30 / 0.91 / 2.46 s.
A full build of 3,000 items took 64 s, mostly MiniLM embedding of 3,000 passages + 3,127 entities + 8,682 facts. [ran]

Not transactional: chunk embeddings are written before OpenIE (`:531` vs `:549`). When OpenIE failed in my run, the chunk
store held 5 chunks without OpenIE. Per `prepare_retrieval_objects` `:1792-1795`, `retrieve()` would then raise
`StateConsistencyError` [code]. The **next** `index()` call repaired the state by extracting the orphans [ran].
An `index_manifest.json` (schema v4) binds the store to the LLM, embedding, prompt schema and graph parameters. A change of model raises
`StateConsistencyError` instead of silently mixing vector spaces (`utils/state_utils.py:256-287`) [code]. The working
directory is `save_dir/{llm}_{embedding}` (`HippoRAG.py:208-210`), so changing either model starts a separate index.

### 2.6 Deletion and update
- `delete(docs_to_delete)` `:595-682` takes **exact passage texts**. The MCP layer adds deletion by `source_id`. It removes
  the chunk's OpenIE rows, decrements per-source fact counts on edges (`_remove_fact_sources_from_graph` `:684-702`),
  deletes facts and entities no longer referenced by any remaining chunk (`remove_sources_from_mapping`
  `state_utils.py:290`), and deletes vertices. Facts or entities shared with other chunks stay. [code]
- [ran] Indexing 4 extra docs + 1 contradicting doc, then deleting them, restored `{24 nodes, 31 edges, 11 facts,
  15 entities}` exactly. Deleting 10 of 3,000 items took 0.64 s.
- **No update or versioning API**: no timestamps, no history, no "supersedes" link. `chunk_metadata.json` holds only the
  arbitrary metadata the caller supplies, returned with results but never used in scoring (`:532-541`, `:800`). [code]

### 2.7 Retrieval: trace
`retrieve()` `:704` → `prepare_retrieval_objects` (lazy) → `get_query_embeddings` `:1818` (a single shared embedding
when the model ignores instructions) → per query:
1. `get_fact_scores` `:1892`: brute-force dot product against all fact embeddings, min-max normalised (no ANN index for the
   Parquet backend).
2. `rerank_facts` `:2124`: top `linking_top_k=5` facts, parsed back from their string form with `ast.literal_eval` (`:2161`),
   then the **LLM recognition-memory filter** `DSPyFilter.rerank` (`rerank.py:103-126`). Exceptions are swallowed and return `[]`
   (`:2173-2175`, `rerank.py:113-115`).
3. If no facts remain, `dense_passage_retrieval` `:1930` runs instead (`:762-764`). Otherwise `graph_search_with_fact_entities`
   `:2008` runs: phrase weight = fact score / #chunks containing the entity (node specificity, `:2064-2065`), averaged per entity;
   only the top-5 phrases are kept (`get_top_k_weights` `:1970`); every passage node gets `dpr_score × passage_node_weight`
   (`:2093-2099`).
4. `run_ppr` `:2177`: `igraph.personalized_pagerank(..., damping=0.5, directed=False, weights='weight',
   reset=..., implementation='prpack')` (`:2204-2212`). Passages are ranked by PPR mass (`:2214-2218`).
Output: `QuerySolution(docs, doc_scores, doc_metadata, graph_seeds=top_k_facts)` (`:773-775`). The reader `qa()` `:1117`
uses the top `qa_top_k=5` passages.

### 2.8 Storage formats and persistence (observed on disk) [ran]
```
save_dir/
  llm_cache/<llm>_cache.sqlite                         # sha256(params+messages) -> response, usage metadata (caches failures too)
  openie_results_ner_<llm>.json                        # optional human-readable copy (save_openie=True)
  <llm>_<embedding>/
    index_manifest.json                                # schema_version 4: embedding identity, components, OpenIE provenance, graph params
    openie_state.json                                  # {"docs":[{"idx","passage","extracted_entities","extracted_triples"}], "provenance":{...}}
    chunk_embeddings/vdb_chunk.parquet                 # columns hash_id ("chunk-<md5>"), content, embedding
    entity_embeddings/vdb_entity.parquet               # content = normalised entity string ("cinderella")
    fact_embeddings/vdb_fact.parquet                   # content = str(tuple) e.g. "('marina', 'born in', 'minsk')"
    chunk_metadata.json                                # {chunk_id: {source_id?, user metadata}}
    graph.pickle                                       # igraph; vertex attrs hash_id, content, name; edge attrs listed in §2.5
```
Disk use for the synthetic benchmark (384-dim MiniLM): 4.1 MB at 300 items, 12 MB at 1,000, 35 MB at 3,000. Optional
backends are Qdrant, Chroma and Milvus (`vector_stores/`, `embedding_store.py:271-301`).

### 2.9 Models: requirements and swapping
- **LLM**: anything behind the OpenAI Chat Completions API. `CacheOpenAI` (`llm/openai_gpt.py:123`) with `llm_base_url` +
  `llm_api_key_env` (commit `94bd935`, "generic OpenAI-compatible path with per-component keys"). The base URL must not
  end in `/chat/completions` (`utils/openai_utils.py:27-40`). `max_tokens` is sent instead of `max_completion_tokens`
  for non-OpenAI hosts (`llm/gateways.py:182-200`). The endpoint must return `usage` or the call fails (`openai_gpt.py:225-226`).
  Other routes: Azure, Bedrock (litellm), Bedrock Mantle, named gateways, local `Transformers/` models, vLLM offline. One LLM
  serves extraction, filter and QA unless `extraction_llm` / `qa_llm` objects are injected (`HippoRAG.py:225-229`).
  **DeepSeek works**: `HippoRAG(llm_model_name="deepseek-flash", llm_base_url="https://api.deepseek.com",
  llm_api_key_env="DEEPSEEK_API_KEY", ...)` [ran]. Use `BaseConfig(response_format={"type":"json_object"})` for OpenIE.
- **Embeddings**: the factory is `embedding_model/__init__.py:238-264`. `Transformers/<hf-id>` gives SentenceTransformer on CPU
  when CUDA is absent (`embedding_model/Transformers.py:25`). The paper default is NV-Embed-v2 (7B, GPU). DeepSeek has no
  embedding endpoint (its `/models` lists only chat models), so embeddings must be local or come from another provider.
  `embedding_provider="openai"` + `embedding_base_url` works for any OpenAI-compatible embedding server.
- **Minimal CPU install** (worked; venv 1.4 GB, of which torch is 671 MB):
  ```
  uv venv /home/user/swm_ext/venvs/hipporag --python 3.11
  uv pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
     --index-strategy unsafe-best-match "torch==2.5.1"
  uv pip install (same index flags) "<HippoRAG checkout>[transformers-embedding]" pytest
  ```
  No vLLM or GPU is needed. torch is imported unconditionally (`utils/embed_utils.py`, `embedding_model/base.py:160`), so there is no torch-free
  path even when a remote embedding API is used. Resolved versions: torch 2.5.1+cpu, transformers 4.45.2, openai 3.66.0,
  sentence-transformers 5.7.0, python-igraph 0.11.8, numpy 2.4.6, pandas 3.1.2. `import hipporag` takes 3.4 s.
- Gotcha: run with `OMP_NUM_THREADS=1` (or set torch threads) when PPR is interleaved with torch encoding on a busy CPU. With default
  threads, PPR p50 rose from 0.3 ms to 60–137 ms because of OpenMP spin-wait contention (`raw/E/ppr_micro2.py`). [ran]

### 2.10 Cost per document and per query (DeepSeek `deepseek-flash`, peak list price $0.30 / $0.006 cached / $1.20 per M tokens) [ran]
| call | n | avg prompt | avg completion (of which reasoning) | max completion | avg latency | approx. $/call |
|---|---|---|---|---|---|---|
| NER (per passage) | 14 | 203 | 143 (129) | 250 | 1.8 s | 0.00023 |
| triples (per passage) | 14 | 525 | 272 (240) | 1,108 | 2.3 s | 0.00048 |
| recognition filter (per query) | 8 | 2,910 (78% served from DeepSeek prompt cache) | 232 (186) | 512 (truncated) | 2.0 s | 0.0004–0.0012 |
| QA reader (per query) | 8 | 773 | 593 (551) | 3,745 | 5.0 s (max 27 s) | 0.0009 |

- Per indexed short passage: about 728 input + 415 output tokens, **about $0.0007 at peak, $0.00036 off-peak**. For comparison, the paper reports
  9.2 M input / 3.0 M output tokens for the 11,656-passage MuSiQue corpus (Table 12), about 790 / 257 per passage. At DeepSeek
  Flash peak prices that is about $0.00055 per passage, or about $6.4 for the corpus [paper + arithmetic]. Reasoning tokens make DeepSeek's
  output about 1.6× larger than Llama-3.3-70B's.
- Per retrieval: one filter call, which can be disabled (see the ablation in §4). Per answered question: + one QA call.
- **Spend for this audit: 53 recorded billed calls = $0.02162, plus one QA call that returned empty content and was not recorded
  (upper bound 800 in + 2,048 out = $0.0027). Total ≤ $0.0243.** The account balance went from $28.95 to $28.94. The calls ran at
  02:15–02:18 UTC on a Wednesday, which is DeepSeek peak time, so peak prices apply. I did not write to `results/cost_ledger.jsonl` because the brief allows
  writes only to this report. Please add this amount to the ledger.

### 2.11 What I ran and the results
1. **Unit tests** (`tests/`, integration scripts excluded because they need provider keys or GPUs): `93 passed, 55 subtests
   passed in 6.48 s` on CPU. [ran]
2. **DeepSeek + MiniLM smoke test** (`raw/E/smoke_deepseek.py`; sample data from `utils/sample_data.py`: 9 docs, 3 queries):
   - Out of the box (`smoke1`): `RuntimeError: NER failed for 2 chunk(s)`. One response was `{"entities": [...]}`; the other
     was the chat reply *"Correct — Erik Hort was born in Montebello, New York."*
   - With `response_format=json_object` (`smoke2`): indexing worked (9 passages, 15 entities, 11 facts, 31 edges, 9.6 s).
     rag_qa gave Recall@1/2/5 = 0.61 / 0.89 / 1.00 and EM 0.67 / F1 0.71. However, the Cinderella query's filter output was truncated at
     512 tokens (455 of them reasoning), failed to parse, and **silently fell back to DPR** (`graph_seeds=[]`).
   - With shims (filter budget 4,096, QA budget 8,192, NER key `entities`→`named_entities`): all queries used the
     graph. The incremental insert of the 4 extra docs + 1 contradicting doc (*"Erik Hort's birthplace is Springfield,
     not Montebello; earlier records were wrong."*) was extracted as the single triple `["Erik Hort", "birthplace",
     "Springfield"]`. **The negation and the correction were dropped.** Both `erik hort birthplace springfield` and
     `erik hort birthplace montebello` were chosen as graph seeds. The reader answered *"Sangamon County (Springfield, Illinois)"*, a
     hallucinated county, for "What county is Erik Hort's birthplace a part of?". After deletion, retrieval returned the
     original Montebello passages and the graph matched its pre-insert state exactly.
3. **CPU scale benchmark without LLM** (`raw/E/scale_bench.py`, results in `raw/E/hipporag_scale_bench.jsonl`). Synthetic "policy rule"
   passages with 3 templated triples each, MiniLM embeddings, identity filter (the paper's w/o-filter setting),
   `OMP_NUM_THREADS=1`:

   | items | graph nodes / edges | full index | +10 items | retrieve p50 / p95 | PPR p50 | delete 10 |
   |---|---|---|---|---|---|---|
   | 300 | 610 / 3,043 | 6.1 s | 0.30 s | 0.85 / 0.96 ms | 0.30 ms | 0.07 s |
   | 1,000 | 2,036 / 17,437 | 21.7 s | 0.91 s | 3.4 / 3.7 ms | 1.4 ms | 0.19 s |
   | 3,000 | 6,127 / 103,604 | 64.1 s | 2.46 s | 14.8 / 16.4 ms | 8.3 ms | 0.64 s |

   Query embedding (MiniLM, CPU) took about 3 ms per query. Top-5 overlap with dense passage retrieval was 0.35–0.58, so PPR re-ranks substantially,
   but synthetic data has no gold labels and therefore says nothing about quality. Synonym edges exploded to 82,922 at 3,000 items because
   templated names exceed the 0.8 cosine threshold under MiniLM. The threshold was tuned for NV-Embed-v2 and must be re-calibrated per
   embedding model. [ran]

### 2.12 Failure modes found with a non-OpenAI reasoning model (DeepSeek V4.1 Flash) [ran]
| problem | where | consequence | fix used (shim in my script, not upstream) |
|---|---|---|---|
| NER one-shot has no instruction in the user turn; the model drifts to `{"entities":...}` or chats | `prompts/templates/ner.py`; parse in `openie_openai.py:64-75` | **whole `index()` batch aborts** (`:241-243`) | `response_format=json_object` + rename the key |
| filter budget 512 tokens is eaten by reasoning | `rerank.py:36` | truncated JSON, `[]` facts, **silent DPR fallback** | pass `max_new_tokens=4096` |
| QA budget (config `max_new_tokens=2048`) | `HippoRAG.py:1159` | empty content, `ValueError`, `rag_qa` aborts (consistent with budget exhaustion: a later QA call used 3,745 completion tokens) | pass 8,192 |
| LLM SQLite cache stores bad responses | `llm/openai_gpt.py:110-117` | re-running replays the same failure | change any request param (or clear the cache) |

### 2.13 Environment and evaluator interfaces
- Evaluators: `evaluation/retrieval_eval.py` (`RetrievalRecall`, Recall@k by exact passage-text match against gold),
  `evaluation/qa_eval.py` (`QAExactMatch`, `QAF1Score`, SQuAD-style normalisation). Inputs are plain lists of strings.
- No agent or environment interface. The MCP server is the closest thing: an agent can call `index`, `retrieve` and `delete` over stdio or HTTP.
- Extension points: inject `extraction_llm`, `qa_llm`, `embedding_model`, `text_preprocessor` (each requires an
  `index_identity` string, `HippoRAG.py:199-201`); replace `rag.openie` (any object with `batch_openie(rows)`) and
  `rag.rerank_filter` (any callable). The unit tests themselves do this (`tests/test_hipporag_state_consistency.py:13-67`).

### 2.14 What is independently reusable
- `run_ppr` + `graph_search_with_fact_entities` (`HippoRAG.py:2008-2218`, about 210 lines, depends only on numpy + igraph):
  the seeding recipe (fact scores → entity weights / #sources, top-k entities, dense prior on item nodes × 0.05, damping 0.5,
  undirected weighted PPR).
- Source-aware edge provenance merge and retraction (`add_new_edges` `:1551-1677`, `_remove_fact_sources_from_graph` `:684-702`):
  a clean pattern for "delete everything learned from episode X".
- Content-hash idempotent ingestion + `index_manifest.json` identity check (`state_utils.py:211-287`).
- SQLite LLM response cache keyed on all generation params (`openai_gpt.py:62-121`).
- OpenIE prompts as a baseline extractor for free text (but see §2.12; they need a stricter instruction for non-OpenAI models).
- MCP server as a ready-made "document memory" tool if we ever want passage memory next to the SWM.

### 2.15 Missing dependencies, datasets and infrastructure
- No missing pieces for the CPU path. GPU-only extras (`vllm==0.6.6.post1`, GritLM, NV-Embed-v2 7B) were not installed. Paper
  numbers cannot be reproduced on CPU at the paper's embedding scale (NV-Embed-v2). Full MuSiQue indexing would cost about $6
  with DeepSeek Flash and was not attempted (outside the $0.20 cap).
- Integration tests (`tests/integration/run_*.py`) need OpenAI, Azure, gateway keys or local model servers; they were not run.

### 2.16 HippoRAG 1 (`legacy` branch, `v1.0.0`) differences [code]
Batch-only research scripts (`src/openie_with_retrieval_option_parallel.py`, `src/create_graph.py`, `src/hipporag.py`
632 lines). Outputs are pickles and TSVs under `output/`. There is **no incremental insert or delete**. Retrieval: LLM NER on the query
(`query_ner`), linking of each query entity to its nearest KG phrase (`link_node_by_dpr` `src/hipporag.py:596-632`, weight
1/#docs = node specificity), PPR with damping 0.1 (default), then doc score = docs×facts×phrases matrix product
(`rank_docs` `:173-294`). An optional ensemble with dense scores is gated by `recognition_threshold=0.9`. Extraction used
gpt-3.5-turbo; the retrievers were Contriever and ColBERTv2.

---

## 3. Related OSU-NLP memory and continual-knowledge work

I listed all 72 public OSU-NLP-Group repos from the org pages on 2026-12-09; the GitHub org API is blocked by the session
proxy. I found **no repository on knowledge editing, memory consolidation or conflict-aware memory** besides those below.
- **"From RAG to Memory: Non-Parametric Continual Learning for LLMs"** (Gutiérrez, Shu, Qi, Zhou, Su; ICML 2025,
  arXiv 2502.14802) is HippoRAG 2 itself (§2). Its "continual learning" means **appending passages to the corpus**.
  §6.3 / Fig. 3 split NQ and MuSiQue into 4 segments and report that HippoRAG 2's advantage over NV-Embed-v2 "remain[s] remarkably consistent"
  as more data arrives, while associative performance "degrades at a similar rate as more information is introduced". [paper]
  Nothing addresses updated or contradicting knowledge or forgetting. Their own error analysis: "Triple filtering and the graph search
  algorithm are the two main sources of errors"; "18% of the samples are left with zero triples after filtering". [paper]
- **LLM-Knowledge-Conflict** ("Adaptive Chameleon or Stubborn Sloth", Xie, Zhang, Chen, Lou, Su; ICLR'24 Spotlight;
  Apache-2.0): an evaluation study, not a mechanism. It found that LLMs "can be highly receptive to external evidence even when that conflicts
  with their parametric memory" when the evidence is coherent, but "demonstrate a strong confirmation bias" when evidence is mixed.
  [paper abstract] This supports **resolving conflicts symbolically before the reader sees them**. My smoke test showed the
  reader picking one of two conflicting retrieved facts and hallucinating around it.
- **ACuRL** ("Autonomous Continual Learning for Environment Adaptation of Computer-Use Agents", NeurIPS'26): **parametric**
  (iterative RL with veRL on Qwen3-VL-8B / UI-TARS-1.5-7B, tasks generated by GPT-5, rewards from a CUAJudge evaluator). It has no external memory store.
  Not audited at source level; it belongs to the agent and skill teams' scope. [README via web]
- Others in the org with adjacent scope, not audited here: SkillWeaver (skill synthesis), WebDreamer (LLM as world model),
  EarlyExperience, GrokkedTransformer and reversal-curse-binding (parametric knowledge).

---

## 4. Key questions answered

**Q1. Consolidation, contradiction resolution, versioning, merging of conflicting facts?** **No.** [code][ran]
- Merging is purely lexical. Facts dedupe only on identical normalised `(s,p,o)` strings (md5 of `str(tuple)`). Entities dedupe on
  the identical normalised string. Near-duplicates get a *synonym edge* (cosine ≥ 0.8), never a merge (`:1278-1352`).
- Conflicts coexist (`birthplace springfield` and `birthplace montebello`). Negation and correction cues are lost by the triple schema. No
  timestamps, versions, trust or recency weighting exist. Edge weight = number of supporting triple occurrences [code], so a stale fact
  repeated in several passages gets more PPR mass than a single correction [inf].
- Where such logic could go if one extended HippoRAG: (a) between OpenIE and `merge_openie_results` (`HippoRAG.py:1406-1459`) for
  entity canonicalisation and same-(s,p) conflict detection against `fact_embedding_store`; (b) per-edge
  `fact_source_counts` already provide provenance for retraction or down-weighting; (c) `rag.rerank_filter` is a pluggable
  hook for recency- or trust-aware selection; (d) `Chunk.metadata` can carry version or validity fields, but scoring ignores them.
  [inf] Doing all of this means building a symbolic knowledge store anyway, so consolidation belongs in our SWM layer,
  with HippoRAG-style indexing (if any) only over evidence text.

**Q2. Typed, executable or predictive knowledge (conditional rules, policies with scope and evidence)?** **No.** Only
passages plus untyped 3-string triples. The graph drops the predicate (edges hold weight and provenance only; §2.8), so
"requires approval from" and "is forbidden for" look identical to PPR. There are no conditions, scopes, types or
pre/postconditions. A rule can be stored as passage text plus JSON metadata and retrieved, but nothing executes or checks it.
[code][ran]

**Q3. Would graph + PPR help over typed symbolic structures with keyword or embedding retrieval at SWM scale (10^2–10^3 items)?**
Evidence:
- The gains of HippoRAG 2 over a strong dense retriever are moderate and concentrate on **multi-hop association over large passage
  corpora**: Recall@5 avg 78.2 vs NV-Embed-v2 73.4 (+4.8). Per dataset: MuSiQue +5.0, 2Wiki +13.9, HotpotQA +1.8, NQ +2.6,
  PopQA +0.7. QA F1 avg 59.8 vs 57.0. On simple factual QA the gains are NQ +1.4 and PopQA +0.5 F1 (Tables 2–3). Corpora are 4k–23k
  passages (Table 1). [paper]
- Ablation (Table 4, R@5 avg 87.1 on the multi-hop sets): **query-to-node instead of query-to-triple drops to 59.6 (−27.5)**,
  NER-to-node 74.6 (−12.5), **without passage nodes (no dense prior) 81.0 (−6.1)**, **without the LLM filter 86.4 (−0.7)**. [paper]
  So the decisive ingredients are (i) dense matching of the query against **atomic statements**, which a typed rule or fact store
  with embedding retrieval already does, and (ii) keeping a dense prior on items. The per-query LLM filter is nearly free to drop.
- With weak retrievers the graph helps more: HippoRAG 1 + Contriever R@5 72.6 vs Contriever 59.9 (+12.7, multi-hop sets;
  HippoRAG 1 Table 2). PPR beat "query nodes only" (56.2) and "nodes & neighbours" (59.2) vs 72.9 (Table 5). [paper] So on CPU with
  a small embedder, PPR is a cheap way to get multi-hop association *if* the queries are multi-hop.
- But the pure entity-graph HippoRAG 1 **hurt** simple QA: NQ F1 55.3 vs NV-Embed-v2 61.9 [paper]. Graph diffusion without a dense
  prior adds noise when the answer is in one item.
- At our scale, retrieval latency is not the issue (§Q4). The costs are 2 LLM calls per item for OpenIE, extraction brittleness, untyped edges and
  no conflict handling.

**Recommendation (Strongly supported for the first half, Inferred for the second):** at hundreds to a few thousand items that
are already atomic and typed, use **typed keys (entity type, action type, page/state id) + BM25/embedding retrieval over
item text** as the primary path. HippoRAG's own ablation shows atomic-fact dense matching is the main effect. The full system adds only
+0.7 to +2.6 R@5 on single-hop sets (PopQA, NQ) and +1.8 to +13.9 on multi-hop sets over a strong dense retriever. Add **PPR as an optional second stage over our own explicit typed graph** (environment
map edges such as page→action→page and rule→entity-type links). Seed it with the matched items, give it a dense prior (weight about 0.05) and 1/#sources
specificity, and use it only for multi-hop queries ("which form reached from page X needs approval Y"). It costs about 1–15 ms on CPU
at this scale. Do not adopt HippoRAG's OpenIE graph for SWM knowledge.

**Q4. Retrieval latency and CPU feasibility.** Feasible. Without the LLM filter: 0.85 / 3.4 / 14.8 ms p50 at 300 / 1k / 3k items
(PPR 0.3 / 1.4 / 8.3 ms, MiniLM query embedding about 3 ms), with `OMP_NUM_THREADS=1`. The LLM filter adds about 2 s and
$0.0004–0.0012 per query with DeepSeek Flash. Indexing is dominated by LLM latency (2 sequential calls, about 4 s per passage, 8
parallel workers) and, on CPU, by embedding (64 s for 3k items + 3k entities + 8.7k facts). Retrieval scales O(N) in brute-force dot
products and reloads all vectors after each index call. Both are fine at ≤ 10^4 items. [ran]

**Q5. Licence.** MIT (main and legacy). The prompts and DSPy filter file are in the MIT repo. LLM-Knowledge-Conflict is Apache-2.0. [code]

---

## 5. Recommendations for our architecture

**Verified**
- V1. HippoRAG 2 runs on CPU with DeepSeek (`llm_base_url` + `llm_api_key_env`) and a local SentenceTransformer
  (`Transformers/<hf-id>`). Install recipe in §2.9; all 93 unit tests pass. It can serve as a **baseline "expansive passage
  memory"** in our experiments, which would test the track's "compressive symbolic WM vs expansive notes memory" claim, provided the three shims in
  §2.12 are applied. Without them, DeepSeek indexing aborts or silently degrades.
- V2. Its knowledge representation is untyped triples plus passages, with no conflict, version or scope semantics; it is unsuitable as the SWM store.
- V3. Incremental insert and exact source-aware delete work, and the expensive work (LLM, embeddings) is done only once per content hash.
  Copy this pattern: content-hash ids, per-source provenance on every derived edge, retraction by source.
- V4. PPR on igraph is milliseconds on CPU at SWM scale. Pin `OMP_NUM_THREADS=1` (or torch threads) when mixing with torch encoders.
- V5. Indexing cost is about $0.0007 per item and retrieval cost is $0 without the filter or about $0.001 with it (DeepSeek Flash, peak).

**Strongly supported** (by paper ablations + my runs)
- S1. Retrieval for the SWM should match queries against **atomic, typed items** (rules, policies, map edges) with dense and
  lexical scores. This is the "query-to-triple" ingredient worth −27.5 R@5 when removed. Skip the per-query LLM recognition filter
  (−0.7 R@5 when removed, +1 LLM call per query).
- S2. Resolve conflicts **before** retrieval reaches the reader: frequency-weighted evidence favours stale repeated facts, and
  LLM readers show confirmation bias with mixed evidence (Knowledge-Conflict paper). Our store needs explicit
  `supersedes`/`valid_from`/`evidence[]`/`scope` fields and a consolidation step on write.
- S3. If we extract knowledge from free text with an LLM, use strict JSON-schema prompts with an explicit instruction per turn,
  per-item failure isolation (not batch abort), and output budgets that account for reasoning tokens.

**Inferred**
- I1. Put graph diffusion (HippoRAG recipe: seeds from matched items, dense prior 0.05, 1/#sources specificity, damping 0.5) on our
  **own typed environment-map / rule graph** as an optional multi-hop stage, triggered when a query mentions ≥ 2 linked entities or when
  first-stage scores are flat. Reuse about 200 lines (`HippoRAG.py:2008-2218`), not the package.
- I2. Synonym edges via embedding cosine thresholds are model-specific (82,922 spurious edges with MiniLM at 0.8 on templated
  names). For an SWM, canonicalise entities explicitly (type + id) instead.
- I3. The HippoRAG MCP server is a cheap way to give an agent a document-memory tool for raw manuals or policies (evidence store), with
  the SWM holding the distilled, typed, versioned knowledge that cites those passages by `source_id`.

---
Sources consulted (web): https://arxiv.org/abs/2502.14802 and https://arxiv.org/html/2502.14802v2 (HippoRAG 2 tables
1–4, 7–10, 12), https://arxiv.org/html/2405.14831 (HippoRAG 1 tables 2, 5), https://arxiv.org/abs/2305.13300,
https://github.com/OSU-NLP-Group/ACuRL, https://github.com/OSU-NLP-Group/LLM-Knowledge-Conflict, GitHub org repository
listing pages 1–3 (https://github.com/orgs/OSU-NLP-Group/repositories).

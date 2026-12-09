# Budget and spend caps

Hard caps for this research track (set 2026-12-09). Every LLM call goes through
`swm.llm.LLMClient`, which records tokens and list-price cost to `results/cost_ledger.jsonl`
and refuses calls once the provider cap is reached.

| resource | available at start | cap for this track | notes |
|---|---|---|---|
| DeepSeek API (V4.1 Flash, V4 Pro) | $28.95 | $20.00 | main executor/teacher models |
| OpenRouter | ~$8.29 (220 credits, 211.71 used) | $6.00 | small open-weight models (Qwen etc.) for the teacher/executor matrix |
| Vast.ai GPU | $11.63 credit | $8.00 | only for SFT baseline if pursued; not yet used |
| local CPU | 4 cores, 15 GB RAM, no GPU | — | |

Rule: smoke test (<$0.10) → pilot (<$1) → controlled run (<$5 each) only after the pilot validates the pipeline.

## Spend so far
See `results/cost_ledger.jsonl` (append-only) and the summary written by `python -m swm.cost_report`.

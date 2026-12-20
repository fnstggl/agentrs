# Budget and spend caps

Hard caps for this research track (set 2026-12-09). Every LLM call goes through
`swm.llm.LLMClient`, which records tokens and list-price cost to `results/cost_ledger.jsonl`
and refuses calls once the provider cap is reached.

| resource | available at start | cap for this track | notes |
|---|---|---|---|
| DeepSeek API (V4.1 Flash, V4 Pro) | $28.95 (Phase I); account topped up by the user to $71.49 at 23:42 | **$57.35** = $27.35 spent in Phase I + **$30 approved for Phase II** (user, 23:42 UTC). Earlier: $20 → $26 → $31 approved, capped at the $28.95 the account held |
| OpenRouter | ~$8.29 (220 credits, 211.71 used) | $6.00 | small open-weight models (Qwen etc.) for the teacher/executor matrix |
| Vast.ai GPU | $11.63 credit | $8.00 | only for SFT baseline if pursued; not yet used |
| local CPU | 4 cores, 15 GB RAM, no GPU | — | |

Rule: smoke test (<$0.10) → pilot (<$1) → controlled run (<$5 each) only after the pilot validates the pipeline.

## Spend so far
See `results/cost_ledger.jsonl` (append-only) and the summary written by `python -m swm.cost_report`.

| time (UTC) | DeepSeek | OpenRouter | Vast.ai | note |
|---|---|---|---|---|
| 04:47 | $9.92 | $5.32 | $0 | DS banking_l1 and banking_l2 waves running |
| 05:35 | $12.69 | $5.61 | $0 | third container restart; GLM banking_l2 stopped at its run caps |
| 06:20 | $14.14 | $5.67 | $0 | banking_l2 done; ≈ $1.9 reserved for the 10:00 runs, ≤ $0.90 for the AB pilot |
| 09:15 | $17.22 | $5.73 | $0 | peak-price runs done (user approved ≈ $2.2 extra at 08:50); AB pilot still running (cap $1.50, $0.76 booked); equal-budget pilot queued for 10:01 (2 × cap $0.45). Headroom under the $20 DeepSeek limit after these: ≈ $1.2 |
| 11:55 | $22.61 | $5.73 | $0 | equal-budget pilot ($0.45) and the pre-registered replication ($4.52 for 4 runs) done; limit $26 |
| 14:33 | $24.76 | $5.73 | $0 | third seed of the replication done ($2.15 for 2 runs). Headroom under the $25.60 global stop: $0.84 |
| 15:11 | $24.76 | $5.90 | $0 | F11 exam on the six equal-budget memories plus no-memory baseline ($0.16, OpenRouter). OpenRouter headroom: $0.10 |
| 21:12 | $27.27 | $5.90 | $0 | equal-budget banking_l1 rerun, 3 + 3 runs ($2.51). DeepSeek reports $1.61 left in the account |
| 23:42 | $27.35 | $5.89 | $0 | Phase II: user topped up DeepSeek (account $71.49) and approved $30 for Phase II; cap set to $57.35. Planned use: skills re-synthesis (≤ $1), integration smoke and acceptance runs on AB and SLB dev (≈ $10–20), a skills learning stream with an on/off comparison (≈ $11–13). The evaluation campaign (≈ $150–250) needs a separate approval |
| 00:42 (12-10) | $29.04 ledgered + ≤ $0.03 unledgered | $5.89 | $0 | Phase II so far ≈ $1.7: live acceptance A/E/H $1.10, WM $0.137, SLB v2 pilot $0.2175, smokes ≈ $0.13. **Unledgered:** aborted SLB pilot attempt 1 (00:22–00:24): ≤ 63 executor calls never reached the ledger, because a snapshot ledger path was broken. Booked here as expected $0.005, upper bound $0.03 (`results/p2_slb/p2dev_slb_v2_pilot_abort1/ABORTED.json`). The runner now pins the ledger. |
| 04:02 (12-10) | $29.21 ledgered + ≤ $0.03 unledgered | $5.89 | $0 | User approved $30 more DeepSeek for round 3; DeepSeek cap 57.35 → 87.35. User guidance: spend mostly on new SWM approaches. Baselines (no memory) are run once per task set and protocol and then reused, never rerun without a change. Committed before this: ablation $1.40, round 2 $12 cap, skills smoke and resynth $1.50 |
| 12-13 | see ledger (≈ $75 DeepSeek) | $5.89 | ≈ $13.5 | User raised DeepSeek cap 87.35 → 95.00 and the Anthropic ceiling to ≈ $150 (in chat): prioritise discovery, do not be bottlenecked by cost, do not make costs exorbitant. |
| 12-14 | DeepSeek $90.71 | $5.89 | $127.57 | User raised the Anthropic ceiling from ≈$150 to $200 (in chat, 2026-12-14) to finish the ServeLearnBench all-windows re-measurement and follow-ups. DeepSeek cap unchanged at $95. |
| 12-17 | (Anthropic: ledger 157.22 before this session; this session 33.41 by 09:20 UTC) | | | User (chat, 2026-12-17): "boost the spending cap, you don't have to ask me each time". This session's single hard cap (all processes, `swm2.carc.budget.SessionBudget`, `/home/user/carc/session/cap.json`) raised from 36 to 96 USD: the track's Anthropic total can reach at most 253.22 USD (was 200). Further raises are allowed by the user without asking; each is recorded here. |

## 2026-12-20: session cap 96 -> 146 USD (hybrid continual-learning track)
- **Authority:** the user, in chat: "feel free to boost the paid budget on anthropic API key if you need it".
- **Recorded in:** `/home/user/carc/session/cap.json`; the previous values are kept in its `history`.
- **Spend before the change:** 86.84 USD.
- **Policy:** the hybrid track runs on the CPU at no cost wherever possible. Paid model calls are used only for the
  base-model ceiling diagnostics and for the hybrid route, where the model invents what the learned language cannot
  express. Each run sits in its own budget group with its own sub-cap.

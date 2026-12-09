# DS banking_l1: where the learners still fail (post-hoc, evaluation side)

Source: `scripts/slb_failures.py` over the four DS-built learner runs (adapt test tasks; failures / total per family and
window), plus the learners' own logged context text (`memory/learning_log.jsonl`, `context_text`). The hidden policy
named below was read from the graded outcomes and the agent's actions only: the learners never see it.

| family | w | swm s0 | swm s1 | notes_c s0 | notes_c s1 |
|---|---|---|---|---|---|
| A_electronics | 0 | 0/6 | 1/6 | 1/6 | 1/6 |
| A_electronics | 1 | 0/4 | 0/4 | 2/4 | 2/4 |
| A_giftcard | 0 | 0/4 | **4/4** | 4/4 | 4/4 |
| A_giftcard | 1 | 0/4 | 0/4 | 4/4 | 4/4 |
| A_giftcard | 2 | 0/4 | 0/4 | 4/4 | 4/4 |
| A_giftcard | 3 | 0/4 | **4/4** | 4/4 | 4/4 |
| A_jewelry | 1 | 0/12 | 0/12 | 12/12 | 12/12 |
| A_jewelry | 2 | 0/4 | 0/4 | 4/4 | 0/4 |
| A_jewelry | 3 | 0/4 | 0/4 | 4/4 | 4/4 |
| C_payee | 0 | 0/6 | 2/6 | 2/6 | 2/6 |
| C_payee | 1 | 2/4 | 2/4 | 2/4 | 4/4 |
| C_payee | 2 | 0/6 | 0/6 | 2/6 | 0/6 |

## SWM s1, giftcards (W0, W3): an exploration gap, not forgetting

The graded test outcomes show that basic-verification gift-card purchases are settled by `deny_case(reason=
verification_required)` (swm s0 does exactly that and scores 100; s1 approves and scores 0).

* At the W0 test (block 7, t=84) s1's memory holds a correct SUPPORTED rule for *verified* accounts and an agenda item
  for basic accounts: "failed before: escalate verification_required; try: approve (gift cards exempt from verification
  band) vs escalate over_limit". The executor follows the agenda and approves.
* At the W3 test (block 28, t=336) the agenda lists every code it has tried as failed: approve, escalate over_limit,
  deny corridor_blocked. It never proposes `deny verification_required`, the one remaining combination of a known
  action and a known reason code. s0 found it earlier, through the same mechanism, by chance.

This is a limitation of the current agenda. It proposes "try next" in free text and does not keep track of which
(action, reason) pairs from the map's vocabulary are still untried. A systematic version would offer the untried pairs
in order. It is general, not benchmark-specific, and is noted as future work (`swm_v3`). It was designed after seeing
dev-scenario data, so it would need a fresh held-out scenario before any claim.

## Consolidated notes (DS builder): giftcards in every window, jewelry from W1

* Same gift-card gap in both seeds and in every window.
* Jewelry W1+ fails 12/12 in both seeds. The W1 hidden change to jewelry is not carried into the rewritten notes.
* The GLM-built notes memory, frozen and run by the same DS executor (transplant), scores 100 on W1 hidden tasks
  (figure `figures/slb_banking_l1/by_window.png`). So this deficit comes from the DS-Flash *notes builder*, not from
  the DS executor. The SWM–notes gap under DS (paired +42.3 [31.0, 53.6] on test Hidden) is therefore partly a
  builder-quality effect of the notes baseline under this model. Under GLM as builder the gap is small and its
  interval includes 0 (+1.6 [-4.0, 7.1]).

# banking_l2 (held out, pre-registered), DeepSeek-V4.1-Flash builds and executes

Pre-registration: `LEDGER.md` 03:38. Learning code frozen at `bcfaed8`; the restore-only resume path added at 05:39
does not change learning (it is verified against the logged context text).

## Primary and secondary results (`results/slb_stats_banking_l2_ds-flash*.json`)

| runs | test Hidden | test FS |
|---|---|---|
| Blind | 23.1 | 90.5 |
| Oracle | 100 | 100 |
| SWM s0 / s1 | 32.3 / 36.6 | 79.1 / 72.6 |
| consolidated notes s0 / s1 | 34.9 / 28.0 | 88.6 / 90.0 |
| paper (DS-Flash): Blind / RAG / CH / Prime | 19.4 / 48.4 / 61.8 / 70.4 | 82.1 / 77.1 / 91.0 / 89.1 |

Paired over tasks × runs (2 vs 2):

| comparison | phase | Hidden | FS |
|---|---|---|---|
| SWM − notes (**primary**) | test | **+3.0 [−4.8, 11.0]** → no difference | −13.4 [−19.9, −7.0] |
| SWM − notes (secondary) | serving | +7.6 [−0.9, 15.7] → no claim | −12.7 [−17.5, −7.9] |
| SWM − Blind | test | +11.3 [4.3, 18.3] | −14.7 [−21.6, −8.0] |
| notes − Blind | test | +8.3 [0.5, 15.9] | −1.2 [−7.0, 4.5] |

Between-run SD of test Hidden: SWM 3.0, notes 4.9.

## Reading

1. The banking_l1 DeepSeek advantage (+42.3) does **not** replicate on the held-out scenario. By the pre-registered
   rule this is "no difference" on Hidden.
2. Both learners gain only about 8–11 points over Blind on Hidden, far below the published CH (61.8) and Prime
   (70.4) for the same executor.
3. **SWM harms fully specified tasks**: −13.4 vs notes and −14.7 vs Blind, both with CIs excluding 0. Notes do no harm
   (−1.2 vs Blind).

## Why SWM loses fully specified tasks: the experiment agenda leaks into settled cases

Example (swm s1, W2, a $321.12 grocery charge that the documents settle; notes approve and score 100): the agent
escalates with `daily_cap`. At that time the memory's agenda held "When jewelry $345.18, overseas merchant, … approve
scored 0 … try: escalate(daily_cap)". The executor applied the suggestion far outside the situation it was written
for.

Count over test tasks: an FS decision is called "agenda-matched" when its reason code appears in a `try:` suggestion
of the agenda injected at that time. This is a crude text match:

| run | FS failures agenda-matched | FS successes agenda-matched |
|---|---|---|
| banking_l2 swm s0 | 18 / 42 (43%) | 16 / 159 (10%) |
| banking_l2 swm s1 | 37 / 55 (67%) | 26 / 146 (18%) |
| banking_l1 swm s0 | 2 / 3 | 4 / 91 |
| banking_l1 swm s1 | 1 / 3 | 14 / 91 |

On banking_l2 the agenda grew to cover many open situations (W0–W4; 6 divergent policies plus multi-leg fallback
tickets), and its suggestions are written in free text with loose situation descriptions. On banking_l1 there were
few FS failures to explain.

The SWM renderer also tells the agent that SUPPORTED rules override the documents. Several FS failures (daily cap,
jewelry, batch) follow over-general rules rather than the agenda.

## Families no method learned (hidden test, every learner and Blind fail most)
- `A_elec_ovs`: electronics, overseas.
- The multi-leg fallback families `F_batch`, `F_limit`, `F_transfer`.
- `B_cap` at W4.
- `A_jewelry` at W0–1.
- `A_travel` at W3.

These need composite reasoning over legs or lines. Neither memory format acquired it from scalar feedback within 500
served episodes.

## What would be needed (not done; post hoc, would need a fresh held-out scenario)
- Scope agenda items to an explicit, machine-checkable situation (field = value constraints taken from the map), and
  render only the items whose situation matches the case.
- Do not let hypotheses override documents. Only rules with evidence from scored episodes that contradict the
  document should.
- `swm_v2` (verified change claims) is running on banking_l2. Partial windows look better than swm (Hidden 54.4 and
  58.3 on its completed windows). It is a post-hoc variant: exploratory only.

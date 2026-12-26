# Does experience transfer to a NEW environment where structure is shared? ServeLearnBench (`p3x_slbx`, 2026-12-17)

Pre-registration: `PREREG.md` (with amendments 1 and 2, each written before the runs it covers). Count-only numbers:
`analysis.json` / `analysis.md` (made by `experiments/swm3/slbx/analyze.py`), `overlap.json`, `overlap_reverse.json`.
Raw traces, notes and task-level files stay on the container in `/home/user/swm_ext/slbx_runs/`.

## 0. Bottom line

The prediction from Continual-ARC (`transfer/GENERALISATION.md` §6) holds, and holds **task by task**. A free
calculation, made before any paid run, marks each target task as P+ (the source's hidden practice fixes a case where
the target's documents are wrong), P- (the source's practice breaks a case the documents get right) or P0 (the source
says nothing new). Given notes from the source, the same Haiku executor behaved as follows:

| pair (direction) | P+ tasks: fresh -> with source notes | P- tasks: fresh -> with notes | P0 tasks: change | whole test set |
|---|---|---|---|---|
| banking_l1 -> banking_l2 (W0+W1) | 13 tasks: **0% -> 87%** | 9 tasks: **96% -> 6%** | -5.8 [-11.4, -0.4] | -2.9 [-10.0, +4.4] |
| banking_l2 W0 -> banking_l1 (W0-W3), amendment 2 | 27 tasks: **0% -> 100%** | 6 tasks: **100% -> 0%** | -4.1 [-8.6, 0.0] | **+8.4 [+1.4, +15.7]** |
| banking_l1 -> retail_l1 (no shared rules, q = 0) | none exist | none exist | | +0.5 [-0.5, +1.5] |

What transfers is RULE content whose antecedent (an attribute the agent can look up) and consequent (a decision and
reason code) are the same in both environments. It transfers with the sign the overlap dictates: an
irrelevant-memory control changes nothing (+0.7), and deleting the shared rules from the notes removes the whole gain
(P+ 0%). The headline therefore depends on the overlap MIX. Forward-pair window 0 (9 P+, 0 P-): +7.2 [-2.5, +16.9].
The pre-registered H1 **misses**, because its CI includes 0. Forward-pair window 1 (4 P+, 9 P-; the target has
revised the electronics limit): **-12.6 [-22.9, -2.2], significant negative transfer**. Reverse pair (27 P+, 6 P-):
**+8.4 [+1.4, +15.7]**.

Pre-registered verdicts:
- H1 miss.
- H2 hit.
- H3 hit.
- H4 miss (Bn - C = +6.5 [-3.1, +16.0]).
- Amendment 2: H5 hit, H6 hit.

By the pre-registered definition ("confirmed" = H1, H2 and H3 all hold), the prediction is **not confirmed as an
aggregate effect** on the forward pair. Its mechanism (H2, H6) is confirmed with near-deterministic task-level effects
in both directions.

## 1. Setup state

- **Feasibility.** The gate passed in about 20 minutes. SLB was cloned at 57aa919 into
  `/home/user/swm_ext/ServeLearnBench` and installed unmodified in `/home/user/swm_ext/venv`. The episodes use the
  OFFICIAL acting loop `servelearnbench.agent.run_episode`, driven by claude-haiku-5-5 through the session's
  `GuardedChat` (group `p3x_slbx`, 20 USD cap). Haiku runs with default settings (adaptive thinking, default
  effort). The official `parallel_tool_calls=false` is reproduced with `disable_parallel_tool_use`.
- **Sealed scenarios.** They were never built. `slbx.bundle` refuses anything but banking_l1, banking_l2 and
  retail_l1. The repository `dataset/` files of the sealed scenarios were never opened.
- **What a scenario is.** A stream of serving tasks split into windows. A hidden policy is fixed within a window and
  can change between windows. After each serving task the agent learns only `Score: n/100.` Held-out test tasks at
  each window's end get no feedback.
  - Banking: one case per episode: card transaction, limit increase or transfer. The agent looks up the case,
    account, merchant and payee, then makes one decision call. Grading is binary on decision + reason code.
  - Retail: multi-turn order operations. Grading is binary on the final database state or the refusal code.
- **Task counts.**
  - banking_l1: 336 serving / 178 test (4 windows).
  - banking_l2: 500 / 387 (5 windows).
  - retail_l1: 720 / 384 (6 windows).
- **Cost.** About 0.0010-0.0016 USD per banking episode and about 0.0025 per retail episode with Haiku. A notes
  learner call costs about 0.005.
- **Fresh agent = perfect document reader.** The fresh agent A scores 51.4 / 61.9 on banking_l2 W0 / W1. A perfect
  reader of the target documents would score 52.7 / 62.3. The fresh agent's errors are almost exactly the documents'
  errors.

## 2. Measured transfer potential (free; before any paid run)

`overlap.py` reproduces the target's own verdict engine exactly on all 387 banking_l2 test tasks. On top of the
target documents it then overlays what the source teaches beyond its own documents (K_dev).

**banking_l1 -> banking_l2 (forward).**
- Interface overlap:
  - 8 of 10 target tools are source tools.
  - 5 of 7 reason codes are shared.
  - **0** merchant, payee or account ids are shared, so only attribute rules can transfer, not entity memory.
- Rule overlap per window:
  - W0: P+ 9 of 74 (4 electronics limit 650, 5 overseas-jewelry corridor), P- 0.
  - W1: P+ 4, P- 9 (the target tightened electronics to 460).
  - W2-W4: P+ 0, P- 20 (the corridor moved to electronics).

**banking_l1 -> retail_l1.** 1 of 10 tools is shared (read_docs). No reason code and no rule is shared (q = 0 by
construction).

**Reverse pair (amendment 2, `overlap_rev.py`).**
- K_notes, the rules actually written in the in-domain banking_l2-W0 notes, coded before the runs:
  - P+ 27 of 178: 20 corridor, 7 electronics.
  - P- 6: 5 from the l2 cap of 4200 against l1's 5000, 1 corridor in l1 W0 where the corridor is not yet active.
- K_dev, a perfect source learner: P+ 42, P- 1.

**Realised content of the three banking_l1 notes** (coded before the runs, `PREREG.md`). The corridor rule is in all
three. The electronics bound is firm for verified accounts and partial or wrong for basic accounts: the source stream
confounded account tier with amount. The notes also carry procedural orders such as "do not call read_docs".

## 3. Memory and arms

**Memory: notes.**
- This is a one-call version of SWM's free-text notes baseline.
- The source serving stream runs in the official order, with 12 tasks per block.
- The notes sit in the executor's system prompt.
- After each block one Haiku learner call rewrites the notes (at most about 450 words) from four inputs:
  - the documents;
  - the current notes;
  - a compact table of up to 96 earlier graded requests;
  - the block's full official episode records.
- It sees nothing else: no answers, categories or windows.
- The memory that transfers is the stream's final notes.
- The header is identical in every notes arm.
- **Cases** = the official SLB RAG store, built from the same stream.

**Source streams.**

| stream | serving tasks | serving mean | notes (words) |
|---|---|---|---|
| bS1 (banking_l1, W0-W3) | 336 | 0.88 | 570 |
| bS2 (banking_l1, W0-W3) | 336 | 0.83 | 479 |
| bS3 (banking_l1, W0-W3) | 336 | 0.83 | 508 |
| rS1 (retail_l1 W0) | 79 | 0.86 | |
| tS1 (banking_l2 W0) | 100 | 0.67 | |
| wS1 (banking_l2 W0, warm start from bS1) | 100 | 0.69 | |

**Arms.** All arms use the same executor and budget. Replicates are listed in `PREREG.md`.

| arm | memory |
|---|---|
| A | fresh agent |
| Bn | source notes, bS1-3 (3 independent memories x 2 reps) |
| Bc | source cases |
| C | irrelevant (retail) notes, length-matched |
| Bx | bS1 notes with the shared rules deleted |
| Bs | the same notes under a "different deployment" header |
| D | in-domain notes |
| W | warm-start notes |
| O | SLB Oracle |
| Bt | reverse pair: tS1 notes on banking_l1 |

Unit of inference = target task. Intervals are paired percentile bootstraps over tasks (10,000 resamples).

## 4. Results (score = 100 x mean reward)

**banking_l2** (target; source banking_l1)

| arm | W0 (74) | W1 (77) | vs A, W0 | vs A, W1 |
|---|---|---|---|---|
| A fresh | 51.4 | 61.9 | | |
| Bn source notes (pooled) | 58.6 | 49.4 | +7.2 [-2.5, +16.9] | **-12.6 [-22.9, -2.2]** |
| Bn per memory (bS1 / bS2 / bS3) | 57.4 / 58.8 / 59.5 | 48.7 / 48.1 / 51.3 | +6.1 / +7.4 / +8.1 | -13.2 / -13.8 / -10.6 |
| Bc source cases (SLB RAG) | 54.1 | 59.7 | +2.7 [-2.0, +8.1] | -2.2 [-5.4, +0.7] |
| C irrelevant notes | 52.0 | 61.0 | +0.7 [-2.7, +4.7] | -0.9 [-2.8, +0.9] |
| Bx source notes, shared rules deleted | 52.7 | 60.4 | +1.4 [-6.1, +8.8] | -1.5 [-8.4, +5.6] |
| Bs source notes, "different deployment" header | 56.3 | 58.4 | +5.0 [-1.8, +12.2] | -3.5 [-9.1, +2.6] |
| D in-domain notes (tS1) | 70.3 | 67.5 | +18.9 [+9.5, +29.7] | +5.6 [-5.6, +16.9] |
| W warm start (bS1 notes, then the W0 stream) | 72.3 | | +20.9 [+10.1, +32.4] (vs D: +2.0 [-8.1, +12.2]) | |
| O oracle | 100 | 100 | +48.6 | +38.1 |

Bn by category, W0: Hidden **+29.5 [+17.6, +42.4]**, Fully Specified **-12.8 [-23.9, -2.1]**.

**Task level (H2), banking_l2 W0+W1.**

| arm | P+ (13) | P0 (129) | P- (9) |
|---|---|---|---|
| A | 0.0 | 59.7 | 96.3 |
| Bn | **87.2** (+87.2 [+75.6, +97.4]) | 53.9 (-5.8 [-11.4, -0.4]) | **5.6** (-90.7 [-100, -81.5]) |
| Bx (shared rules deleted) | 0.0 | 59.3 | 100.0 |
| Bs (scoped header) | 64.1 | 56.1 | 66.7 |
| Bc (cases) | 7.7 | 59.3 | 94.4 |
| C (irrelevant) | 0.0 | 59.3 | 100.0 |
| D (in-domain) | 76.9 | 69.8 | 44.4 |

H2 contrast (P+ minus P0): +93.0 [+79.9, +104.9].

**retail_l1** (target; source banking_l1). Bn - A = +0.4 [-1.9, +2.6] on W0 and +0.5 [0, +1.3] on W1, with the same
outcome on all three memories. The in-domain retail notes (D) score **100.0** against A's 55.3 (+44.7), so experience
is very valuable at home and worth nothing across a domain gap.

**banking_l1 source home check, W3.** The source notes score 97.2 against A's 50.0 (+47.2 [+32.6, +61.8]). The
memory is near-complete at home; a target receives only its overlapping part.

**Reverse pair (H5, H6).**
- Bt - A over 178 tasks: **+8.4 [+1.4, +15.7]**.
- By K_notes class:
  - P+ 100.0 vs 0.0;
  - P- 0.0 vs 100.0;
  - P0 -4.1.
- By K_dev class (perfect-learner classes): P+ +67.9, P0 -9.3. The gap is the electronics bracket the notes learned
  wrongly (545 instead of 650).

## 5. What this says about generalisation

1. **The overlap law.** A rule transfers when its condition and its decision mean the same thing in both
   environments. The fresh agent behaves like a document reader. The agent with notes applies the notes almost
   deterministically: the application rate is 0.87-1.0 on both P+ and P- tasks.
   - A first-order account of the aggregate is Delta ~ a+ q+ - a- q- + (1 - q+ - q-) delta0. Here q+ and q- are the
     P+ and P- fractions, a+ and a- are about 0.9 and delta0 is about -4 to -6 points.
   - This is a decomposition, not an out-of-sample forecast: a+, a- and delta0 are measured on the same runs. What
     it shows is that the free counts q+ and q- fix the sign, and with a nearly constant application rate the size.
     Plugging in the free counts and the measured class rates gives:
     - forward W0: +5.5 predicted, +7.2 observed;
     - forward W1: -10.9 predicted, -12.6 observed;
     - reverse: +8.5 predicted, +8.4 observed;
     - retail: about 0 predicted, +0.5 observed.
   - **Continual-ARC (q ~ 0, no transfer) and SLB (q > 0, transfer with the sign of q+ - q-) are the same law.**
2. **Content, not format.** The irrelevant length-matched memory gives +0.7. Deleting only the shared rules gives
   P+ 0%. A different-domain memory gives retail +0.5. Memory adds nothing as a "prior over procedure". On P0 tasks it
   costs a little.
3. **Distilled rules transfer; raw episodes do not.** The official RAG store (Bc) reaches only 7.7% on P+ tasks: BM25
   over request text retrieves cases with different entities and wording, and the cases state no rule. The notes
   learner's abstraction (attribute -> decision) is what makes experience portable.
4. **Transfer cannot tell a shared rule from a revised one.** The P- losses (W1, and the cap in the reverse pair) come
   from rules that are structurally shared but have different values in the target. Telling the agent where the notes
   come from (Bs) is a hedge, not information: it gives back part of the harm (P- 6% -> 67%) and part of the gain
   (P+ 87% -> 64%). The net over W0+W1 is +3.5 [-0.7, +8.0] against Bn.

   Only the target's own feedback can settle which shared rules still hold. With that feedback, warm-starting from
   source notes ends where in-domain learning ends (W vs D +2.0 [-8.1, +12.2]; one stream each). On the serving stream
   it raised Hidden accuracy (0.40 vs 0.26) and lowered Fully Specified accuracy (0.85 vs 0.89), so the
   gains and losses net out there as well.
5. **Implication for the architecture.** The transferable unit is a *verified, attribute-keyed rule with its
   antecedent stated in observable fields*, not an episode and not a procedure.

   A continual learner that is meant to generalise should:
   - (a) store rules in that form;
   - (b) keep per-environment validity (a rule is a hypothesis in a new environment until the environment's own
     score confirms it);
   - (c) measure q+ / q- between environments before relying on old memory. This measurement is free, as done here.

   On Continual-ARC there is nothing to store at the rule level that recurs. Here there is, and it is exactly what moves.

## 6. Exploratory findings (not pre-registered)

**Where the P0 cost comes from.**
- Before the runs I predicted (`PREREG.md`, note before the first notes arm) that procedural orders in the notes
  ("do not read the documents"; approve/deny/escalate only) would break banking_l2's multi-part forms. **That
  prediction was wrong.**
  - Bn used execute_leg on 67-73% of ranked cases against 79% for A.
  - It used decide_batch on 100% of batches.
  - It lost P0 points mainly on SINGLE requests (-7.7), not on ranked (-4.0) or batch (0.0) cases.
- A post-hoc breakdown puts the largest identifiable P0 loss on 4 limit requests between 4,200 and 5,000 (A 4/4,
  Bn 0/4). The source notes carry the source's documented cap of 5,000 into a target whose documents, correctly, say
  4,200.
- This is the "documented value" channel. K_full includes it; K_dev, the forward primary, did not. In the reverse
  pair K_notes included it and predicted those P- tasks correctly.

**Procedure use.** With source notes the executor reads the documents much less: read_docs in 4-47% of episodes
against 100% for A. It also makes fewer tool calls (4.3-5.0 vs 8.1 per episode). The score impact of this was small.

## 7. What would make this wrong

- **Few rules behind many tasks.** P+ and P- tasks are ladders that straddle the same two or three thresholds. The
  bootstrap over tasks understates the uncertainty about OTHER rules: the effective number of independent units for
  the task-level law is the number of distinct shared or revised rules (about 3 per direction), not 13+9 or 27+6
  tasks.
- **SLB is built for this.** Thresholds are deterministic boundaries with no noise, and a fresh agent equals a
  document reader. Real deployments with noisy outcomes, overlapping rules or agents that do not follow notes would
  show weaker coupling.
- **One executor and learner.** Haiku 5.5 plays both roles with one notes design. A stronger executor might weigh
  notes against local documents (less P- harm, maybe less P+ gain). A different learner might not confound tier with
  amount.
- **The forward aggregate is underpowered.** 74 and 77 tasks per window, with the effect carried by 9 + 4 tasks. A
  null or reversed aggregate on another pair would not contradict the task-level law. It would only reflect a
  different q+ / q- mix, which is why the mix must be reported with any transfer number.
- **Coding risk.** The reverse-pair K_notes classes were coded by hand from the notes. This was done before the runs,
  and the K_dev classes, computed with no coding, show the same pattern.
- **Mid-run change to the budget reader.** Part-way through (after the source streams and the first test arms),
  `slbx.py` replaced the session budget's full-ledger re-read with an incremental reader. It was verified exactly
  equal on a frozen copy of the ledger (`slbx.FastBudget`). Its only effect is speed: the lock had serialised all
  processes. It cannot affect agent behaviour, but the final `slbx.py` hash differs from the pre-registered one
  (e6866ab3...).
- **Retail spread.** Retail W1 barely moves between arms (A 37.5, Bn 38.0; no in-domain or oracle arm was run on W1):
  the hidden cases there fail the same way under every banking memory. That null is robust but says little about
  small effects.

## 8. Cost and files

- **Group `p3x_slbx`: 8.15 USD of the 20.00 cap.** This is 42,197 model calls: 5,474 test episodes, 6 learning
  streams with 1,287 serving episodes, and 109 learner calls (0.65 USD). Smoke and dev runs cost 0.03 USD.
- **Code**, `experiments/swm3/slbx/`:
  - `slbx.py` (client and episode plumbing);
  - `run.py` (learn / test);
  - `overlap.py` and `overlap_rev.py` (free measures);
  - `analyze.py` (pre-registered analysis plus labelled exploratory diagnostics);
  - `chain.sh`.
- **Results**, `results/swm3/slbx/`: `PREREG.md`, `RESULTS.md`, `analysis.json`, `analysis.md`, `overlap.json`,
  `overlap_reverse.json`. These are counts only: no task text, ids or notes.

## 9. Revision-gated transfer (amendments 3 and 4; group `p3x_slbx2`, 5.87 of 12.00 USD)

**Question.** Can a transferred rule be treated as a hypothesis in the new environment? It would be kept while the
new environment's own evidence agrees with it and demoted when that evidence contradicts it. If so, the P+ gain
should be kept and the P- loss avoided. Pre-registered as amendment 3 before any call of this group. Amendment 4 is
an exploratory post-hoc fix, written before it ran. Numbers: `analysis_gate.md` / `analysis_gate.json`
(`analyze_gate.py`).

**The target's documents cannot be the gate (logical; no run needed).**
- Every SLB hidden rule deviates from the documents by construction.
- Both banking tiers print the same values on the shared axes (electronics $500; "no regional restriction").
- So the rule behind each of the 13 forward P+ tasks AND each of the 9 P- tasks conflicts with the target documents.
- A docs-gate therefore equals the fresh agent exactly where transfer matters.
- The only admissible evidence that separates a still-valid rule from a revised one is the target's graded serving
  feedback.

**Mechanism (`gate.py`).**
- One Haiku call turns the source's final notes into JSON rules: conditions over looked-up fields, an action and a
  reason.
- The target's serving stream runs in the official order, 12 tasks per block, with blocks never crossing a window.
- After each block every rule is checked mechanically against the block's graded single-request episodes:
  - the rule matches and the agent took its decision: success if the score is 100, failure if it is 0;
  - the rule matches and another decision scored 100: failure;
  - (amendment 4 only) the rule matches and another decision scored 0: +0.5 success.
- The posterior is Beta(1.5 + S, 1 + F), with S and F discounted by 0.8 per block.
- A rule is shown while its posterior mean is >= 0.5, labelled CONFIRMED or UNVERIFIED.
- Amendment 4 also hides rules that use a field the target never exposes.
- Each window's test tasks use the snapshot taken at the end of that window's serving.

**Forward pair, banking_l1 -> banking_l2, W0+W1 (151 tasks).**

| arm | P+ (13) | P- (9, all W1) | P0 (129) | whole set | vs fresh | vs plain notes |
|---|---|---|---|---|---|---|
| A fresh | 0.0 | 96.3 | 59.7 | 56.7 | | |
| Bn plain notes | 87.2 | 5.6 | 53.9 | 53.9 | -2.9 [-10.0, +4.4] | |
| Bs "different deployment" header | 64.1 | 66.7 | 56.1 | 57.4 | +0.7 | +3.5 |
| G0 gate at time zero (rules, no target evidence yet) | 51.3 | 63.0 | 59.4 | 58.9 | +2.2 [-1.6, +6.2] | +5.1 [-0.3, +10.6] |
| **G revision gate** (amendment 3; 3 streams) | 69.2 | **100.0** | 57.9 | **61.4** | **+4.6 [+0.2, +9.1]** | **+7.5 [+2.2, +13.1]** |
| Gb revision gate, amendment 4 (3 streams) | **84.6** | **100.0** | 57.1 | 62.0 | +5.3 [+0.7, +10.2] | +8.2 [+2.9, +13.7] |
| T target learning only (notes from empty) | 69.2 | 100.0 | 80.2 | **80.5** | +23.7 [+15.9, +31.6] | |
| GT gate + target notes learner | 92.3 | 0.0 | 77.1 | 73.8 | +17.1 [+7.4, +26.6] | (vs T -6.6 [-14.6, +1.0]) |

- **H7 holds.** On the P- tasks the gate scores 100.0 against plain notes' 5.6 (+94.4 [+87.0, +100]). On the P+ tasks
  G - A = +69.2 [+51.3, +84.6].
- **H8 holds.** Both whole-set CIs exclude 0.
- **Over time.** In all three gate streams the revised rule (approve electronics up to $640.83) was contradicted
  within W1's first 2-3 blocks (gS1 block 1, gS2 block 2, gS3 block 2), and it was contradicted at the window end.
  The 0.8 discount makes it be shown again and re-demoted (gS1 block 4; gS2 blocks 6-7; gS3 blocks 5 and 7). A test snapshot taken
  in such a block would have shown it again. The corridor rule, valid in both windows, stayed shown and was
  CONFIRMED.
- **P+ retention.** It is 69% with G and 85% with Gb, against plain notes' 87%. The cost is visible already at time
  zero (G0 51%): the "hypothesis / UNVERIFIED" framing and the extraction lower how often the executor applies a
  rule. The "different deployment" header shows the same cost (64%).

**Reverse pair, banking_l2 W0 -> banking_l1 W0-W3 (178 tasks; K_notes classes).**

| arm | P+ (27) | P- (6) | P0 (145) | whole set | vs fresh |
|---|---|---|---|---|---|
| A fresh | 0.0 | 100.0 | 59.7 | 52.0 | |
| Bt plain notes | 100.0 | 0.0 | 55.5 | 60.4 | +8.4 [+1.4, +15.7] |
| G0r gate at time zero | 33.3 | 50.0 | 53.1 | 50.0 | |
| **Gr revision gate (amendment 3)** | 35.2 | 58.3 | 52.1 | 49.7 | **-2.2 [-7.0, +2.5]** |
| Grb revision gate, amendment 4 (post hoc) | **100.0** | 25.0 | 56.5 | **62.1** | **+10.1 [+3.9, +16.6]** (vs Bt +1.7 [-2.2, +5.6]) |
| Tr target learning only (in-domain notes at each window end) | 100.0 | 100.0 | 94.5 | **95.5** | +43.5 |

- **H9 fails.** The gate improves P- over plain notes (58.3 vs 0, as predicted), but the whole set is -2.2.
- **The cause was predicted in amendment 3.** The corridor rule is FALSE in banking_l1 W0 and TRUE from W1.
  - The gate demoted it in W0 (6 failures).
  - It kept it hidden through W1: there the agent's alternative (approve) fails, and amendment 3 counts that as no
    evidence. W1 P+ fell to 7.7%.
- **Amendment 4 repairs this** by counting that alternative failure as weak support. The corridor rule came back as
  UNVERIFIED by W1 block 2 and was CONFIRMED by block 6. P+ was 100%, and on the forward pair nothing was lost.
  - It is post hoc and one stream.
  - It also lets a partly-wrong rule survive. The P- cap tasks recover only 25%: "deny above $4200" is right above
    $5000 and wrong between, so its Beta mixes successes and failures and the rule stays shown.
  - The gate tests rules as given. It cannot move a threshold.

**What this establishes.**
1. **Gating removes the revision harm when the revision is visible in serving feedback.** On the forward pair, P- went
   from 6% to 100% in all three streams, and the gate beats plain transfer on the whole set (+7.5 to +8.2). It is the
   only transfer arm with a significant positive whole-set effect over both windows (+4.6 to +5.3).
2. **Gating costs part of the P+ gain.** Treating rules as unverified makes the executor apply them less; amendment 4
   brought retention back to 85-100%.
3. **The evidence model must treat the alternative's failures as evidence.** Without that, a gate cannot follow a
   rule that disappears and comes back. This is the non-monotonic case, and it is SLB's L3 tier.
4. **Target learning dominates once a window of target feedback exists.** T scores 80.5 against Gb's 62.0 on the
   forward pair; Tr scores 95.5 against Grb's 62.1 on the reverse pair. Transfer is worth most before target evidence
   accumulates, and as a prior to the target learner: GT beats T in W0 (+10.8 [0.0, +22.3]).
5. **The gate must cover every rule, not only transferred ones.** In GT the gate correctly demoted the transferred
   electronics rule in W1. But the free-text TARGET notes, which had learned "approve electronics up to $650" in W0
   where it was true, were not revised: the learner blamed the same-day total instead. GT therefore scored 0% on P-
   and fell 23 points below T in W1. The other free-text target learner (T) did revise. The free-text learner revised
   in 1 of 2 streams; the per-rule gate revised in 6 of 6. This points to an architecture in which every rule,
   whether transferred or learned locally, carries a per-environment, discounted Beta status updated mechanically
   from graded outcomes.

**What would make this wrong.**
- **Few streams.** Each gate arm is one stream per source memory (3 forward, 1 reverse). T and GT are one stream each.
- **Amendment 4 is post hoc.** It was motivated by the reverse-pair failure and tested on that pair; the forward pair
  is only a no-harm check.
- **Few rules.** The P+ and P- classes rest on 2-3 rules per direction.
- **Extraction risk.** Haiku's rule extraction can misstate conditions: it turned "100 at $71.60-$832.11" into amount
  bounds, and in the reverse pair dropped the precedence between rules. Some of the gate's P+ cost may be extraction,
  not gating.
- **Label effect.** The CONFIRMED / UNVERIFIED label changes how often the executor applies a rule. Part of the
  measured effect is framing.
- **Snapshot timing.** The 0.8 discount re-tests a demoted rule. A test snapshot taken in a re-test block shows it
  again.
- **Evidence supply.** The gate needs matching single-request cases in serving. Rules for rare cases or multi-part
  forms get no evidence.

**Files.**
- `experiments/swm3/slbx/gate.py` (sha256 230b897f...)
- `experiments/swm3/slbx/analyze_gate.py`
- `experiments/swm3/slbx/gchain.sh`
- `experiments/swm3/slbx/gwait.sh`
- `results/swm3/slbx/analysis_gate.{md,json}`
- `PREREG.md` amendments 3 and 4
- Raw streams and snapshots: `/home/user/swm_ext/slbx_runs/gate_*`

## 10. Form-level transfer and acquisition speed (amendment 5; group `p3x_slbx3`, 2.52 of 10.00 USD)

**Question (compounding as inductive-bias learning).** Does source experience make ACQUISITION of a new environment
faster when it transfers rule FORMS whose parameters are re-estimated from the target's own outcomes? A form is a
condition structure on looked-up attributes, a decision, and FREE thresholds or sets. The values are not carried.
Pre-registered (amendment 5) before any call of this group. Numbers: `analysis_forms.md` / `analysis_forms.json`
(`analyze_forms.py`).

**Mechanism (`forms.py`).**
- **Extraction.** One Haiku call per source turns the final notes into forms of three types:
  - threshold forms (e.g. "electronics, verified: amount above θ -> escalate over_limit, else approve");
  - set forms (e.g. "overseas: category in S -> deny corridor_blocked");
  - fixed rules.
  The source's values are dropped.
- **Estimation**, from the target's graded single-request serving episodes, with weights discounted by 0.8 per block:
  - Threshold: a decision scoring 100 places the amount on that decision's side (weight 1); a decision scoring 0
    places it weakly on the other side (weight 0.5). θ minimises the weighted misclassification.
  - Set: membership is the net weighted evidence.
  - Fixed: the amendment-4 gate.
- **Display.** Each form is shown with its current estimate, or as "not yet estimated here: follow the documents".
- **Pre-run correction.** One extraction-prompt correction was made before any target run (PREREG): Haiku first kept
  "overseas jewelry -> deny" as a fixed rule.

**Acquisition on the target's serving stream** (banking_l2, W0 then W1; 100 serving tasks per window, blocks of 12;
every arm serves the same tasks in the same order).

| arm | window-mean serving accuracy W0 / W1 | blocks to criterion (mean of 3 blocks >= 0.80), W0 / W1 |
|---|---|---|
| A0 fresh (no memory) | 0.64 / 0.69 | not reached / not reached |
| Gb gate (amendment 4; 3 streams) | 0.68 / 0.68 | median not reached / not reached (one stream: 6 / 6) |
| **F form-level transfer (3 streams)** | 0.66 / 0.67 | **not reached / not reached** (one stream: W1 5) |
| T target learning only (notes) | 0.71 / 0.86 | **6 / 2** |
| GT gate + target notes | 0.72 / 0.76 | not reached / 5 |
| FT forms + target notes | 0.71 / 0.83 | 6 / **1** |

Paired over the 200 serving tasks:
- F - T = -12.0 [-17.5, -6.5]; F - A0 = 0.0 [-4.0, +4.2].
- FT - T = -1.5 [-6.5, +3.5]; in the first 3 blocks of each window, +5.6 [-1.4, +13.9].

**Test** (banking_l2 W0+W1; P+ 13, P- 9, R+ 5, P0 124). R+ is the new free class: W1 electronics amounts between
$460 and $500. There the documents and the source VALUE both approve; only the source FORM with the TARGET's
parameter gets them right.

| arm | P+ | P- | R+ | P0 | all |
|---|---|---|---|---|---|
| A fresh | 0.0 | 96.3 | 0.0 | 62.1 | 56.7 |
| Bn plain notes | 87.2 | 5.6 | 0.0 | 56.0 | 53.9 |
| Gb gate (amendment 4) | 84.6 | 100.0 | 0.0 | 59.4 | 62.0 |
| **F form-level** | 76.9 | 96.3 | **80.0** | 59.7 | **64.0** |
| T target learning only | 69.2 | 100.0 | 100.0 | 79.4 | 80.5 |
| GT gate + notes | 92.3 | 0.0 | 0.0 | 80.2 | 73.8 |
| FT forms + notes | 69.2 | 88.9 | 40.0 | 91.9 | **88.1** |

Contrasts:
- F - A = +7.3 [+2.2, +12.6].
- F - Bn = +10.2 [+3.9, +16.8].
- F - Gb = +2.0 [-2.2, +6.4]; on P- and R+ together, **+26.2 [+2.4, +50.0]**.
- FT - T = **+7.6 [+2.0, +13.6]** (P0 +12.5; R+ -60).
- FT - GT = +14.2 [+7.6, +21.2].

**Reverse pair** (forms from the banking_l2-W0 notes onto banking_l1 W0-W3, one stream, 178 tasks). Fr scores 74.7:

| vs | difference |
|---|---|
| A | **+22.8 [+16.3, +29.5]** |
| plain notes Bt | +14.3 [+9.3, +19.7] |
| gate Grb | +12.6 [+7.6, +18.0] |
| target-only learner (in-domain notes) | -20.8 |

- **P+ 100%, P- 100%.** The cap form was re-estimated to $4,975-$5,035 (truth $5,000), where the gate kept only 25%.
- **P0 +9.3 against A.** The electronics form was re-estimated to $642-$670 (truth $650), where the source notes
  had said $545.

**Pre-registered decision.** Compounding is supported only if (i), (ii) and (iii) all hold.
- **(i) Fails decisively.** F does not reach criterion in either window (median over three streams), and F - T on
  serving accuracy is -12.0 [-17.5, -6.5]. Form-level transfer by itself acquires no faster than a fresh agent.
- **(ii) Fails narrowly.** F - A on P+ = +76.9 [+69.2, +84.6], but F (76.9) misses "Bn - 10" (77.2) by 0.3 points.
- **(iii) Holds.** F beats the gate on revised rules: P- plus R+ +26.2 [+2.4, +50.0]. R+ goes from 0% to 80%, and
  reverse P- from 25% to 100%.

**Compounding, as defined, is NOT supported.**

**Why it is not, mechanically.**
1. **The source's forms cover only a small part of what the target must acquire.** Of the 200 W0+W1 serving tasks:

   | serving tasks | count |
   |---|---|
   | the documents decide correctly | 133 |
   | hidden; the source's forms with target parameters fix them | **17** |
   | hidden; governed by target-only forms (same-day cap, travel limit, new-payee threshold) | **50** |

   Acquisition speed over the window is bounded by those 50, which no source form names. On the 17 form-governed
   serving tasks (exploratory; `form_tasks.py`), forms do acquire faster:

   | arm | W0 | W1 |
   |---|---|---|
   | F | 0.50 | 0.62 |
   | target-only learner T | 0.30 | 0.71 |
   | fresh | 0.00 | 0.00 |

   In W0 mid-window (blocks 3-5) F scores 0.83 against T's 0.00; n is tiny. Baxter's bound applies: transferred
   bias helps only on the part of the target's hypothesis space it spans. Here that is 17 of 67 hidden serving
   tasks.
2. **A mechanical estimator cannot add forms.** F has no way to propose a NEW form. The target-only learner (notes)
   can, and it wins the window.
3. **Forms plus local learning is the combination that helps (one stream each, exploratory).** FT reaches criterion
   in W1 one block before T (1 vs 2), ties in W0 (6 vs 6), and is +7.6 on the test. But its R+ dropped to 40%: the
   free-text target notes override the re-estimated threshold.
4. **The estimator's weak-evidence rule is wrong under rule interaction.** In W0 the verified-electronics threshold
   was estimated at about $710, against a truth of $650. Some "escalate over_limit scored 0" cases failed because the
   right answer was escalate daily_cap (another rule), not because the amount was below the threshold. In W1 it
   recovered to $464-$486 (truth $460).

**What would make this wrong.**
- **Few streams.** F has 3 streams; FT, T, GT, Fr and A0 have one each. Blocks of 12 tasks are noisy, so a 3-block
  criterion at 0.80 is a coarse instrument.
- **Same-session baselines.** The T and Gb streams were run in the previous section's session (same code, earlier
  hours).
- **Extraction variance.** Extraction quality varies by source: one bS2 form is nonsense ("basic electronics ->
  deny restricted_payee"), and category spellings were wrong ("gift_card").
- **Tiny form-governed sample.** The class rests on 17 serving tasks and 5 R+ test tasks.
- **Weak-evidence rule.** It needs rule-interaction awareness (a failure is informative about θ only if no other rule
  could be why).
- **Bundled hybrid.** FT gives the executor both estimated forms and free-text notes. When they disagree the
  executor's resolution is uncontrolled.
- **Interrupted replicate.** A container restart cut one FT W1 test replicate (38 of 77). It was resumed to 77 with
  the same snapshot; no other effect.

**What would take it over the edge (from these mechanics).**
- The compounding claim needs a target whose hidden practice is MOSTLY spanned by source forms. Example: a sequence
  of environments sharing most rule forms with drifting parameters, such as banking_l1 -> banking_l2 -> banking_l3 if
  it were not sealed, or a generated family.
- It also needs a learner that can add new forms (proposal) as well as re-estimate parameters of transferred ones
  (estimation), with interaction-aware evidence.
- Measure acquisition then on the spanned-versus-unspanned split. The prediction from section 5 holds at the form
  level: acquisition speed-up = coverage of the target's hidden forms by the source's forms x the per-form gain.

**Files.**
- `experiments/swm3/slbx/forms.py` (sha256 cf5f1fc5...)
- `experiments/swm3/slbx/overlap_forms.py`
- `experiments/swm3/slbx/form_tasks.py`
- `experiments/swm3/slbx/analyze_forms.py`
- `experiments/swm3/slbx/fwait.sh`
- `results/swm3/slbx/analysis_forms.{md,json}`
- Raw streams: `/home/user/swm_ext/slbx_runs/forms_*`

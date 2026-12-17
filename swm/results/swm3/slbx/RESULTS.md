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

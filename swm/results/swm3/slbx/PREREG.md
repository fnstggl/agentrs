# Pre-registration: does accumulated experience transfer to a NEW ServeLearnBench environment? (`p3x_slbx`)

Written 2026-12-17 before any measured run (only the development runs listed below were made). Code:
`experiments/swm3/slbx/{slbx.py,run.py,overlap.py}` (sha256 at the end; `analyze.py` is written after this file and
implements exactly the analysis below). Benchmark: Infini-AI-Lab/ServeLearnBench @ 57aa919 (Apache-2.0), cloned to
`/home/user/swm_ext/ServeLearnBench`, installed unmodified into `/home/user/swm_ext/venv`. Development scenarios only
(banking_l1, banking_l2, retail_l1); the six sealed scenarios are never built (`slbx.bundle` refuses them).

## Question and prediction (from `results/swm3/transfer/GENERALISATION.md` §6 / `THEORY.md`)

On Continual-ARC experience could not transfer because families share no structure (q ~ 0). The theory predicts that
experience transfers exactly where the target's hidden practice is ALREADY PRESENT in the source's, and with the sign
the overlap dictates: positive where the source rule still holds, negative where the target has revised it, none
where the domains share nothing.

## Free overlap measurement (done; `overlap.py` -> `overlap.json`, no model call)

For every banking_l2 test task the verdict of a perfect reader of the TARGET documents (v_D) and of the target
documents overridden by everything the SOURCE (banking_l1, final window) teaches beyond its own documents (v_S:
electronics limit 650 instead of 500, overseas-jewelry corridor deny, gift cards on basic accounts deny, the
restricted roster) are compared with the truth (target engine `verdict_under`, reproduced exactly on all 387 test
tasks). P+ = source knowledge fixes a task the documents get wrong; P- = it breaks a task the documents get right.

| banking_l2 test window | n | docs right | source-informed right | P+ (rule) | P- (rule) |
|---|---|---|---|---|---|
| W0 | 74 | 39 | 48 | 9 (4 elec650, 5 jewelry corridor) | 0 |
| W1 | 77 | 48 | 43 | 4 (jewelry corridor) | 9 (elec650: target tightened to 460) |
| W2-W4 | 236 | 140 | 120 | 0 | 20 (corridor moved to electronics; elec650) |

Interface overlap: 8 of 10 target tools are source tools; 5 of 7 target reason codes are source codes; ZERO shared
merchant, payee or account ids (only attribute rules can transfer, not entity memory). banking_l1 -> retail_l1:
1 of 10 tools shared (read_docs), no shared reason code, no shared rule (q = 0 by construction).

## Memory (explicit)

**Notes** (the simplest credible SWM-style memory; the free-text notes baseline of `swm2.learner.notes_block`, re-
implemented as one call): the source serving stream is served in the official order, 12 tasks per block, with the
current notes in the executor's system prompt; after each block ONE learner call (same model, claude-haiku-5-5)
rewrites the notes (<= 450 words) from: the documents, the current notes, a compact table of the last <= 96 earlier
graded requests (request, looked-up facts, state-changing calls, score) and the block's full episode records (the
official `protocol.episode_record`: instruction, every step, `Score: n/100.`). Nothing else (no task ids, categories,
windows, answers). The memory transferred is the FINAL notes of the stream. Header shown to the executor, identical
in every notes arm (relevant, irrelevant, in-domain): "Notes from your own earlier serving experience ... The
environment may change over time."

**Cases**: the official SLB RAG memory (BM25 top-8 over the source stream's episode records, official header),
built from the same source stream.

## Runs

Sources (learning on; run ids `p3x_slbx_<stream>`):
- `bS1`, `bS2`, `bS3`: banking_l1, all 4 windows (336 serving tasks each), three independent streams.
- `rS1`: retail_l1 window 0 (79 serving tasks): the IRRELEVANT memory for banking targets, and the in-domain
  reference for retail.
- `tS1`: banking_l2 window 0 (100 serving tasks): the in-domain reference for banking_l2.

Target tests (frozen memory, no learning; executor and budget identical in every arm: claude-haiku-5-5 default
settings, official loop, 50 tool calls, 100 turns):

| target | arm | memory | reps |
|---|---|---|---|
| banking_l2 W0 (74), W1 (77) | A | none (fresh agent = SLB Blind) | 3 |
| | Bn | notes of bS1, bS2, bS3 | 2 each |
| | Bc | cases of bS1 | 2 |
| | C | notes of rS1 cut/padded to the length of bS1's notes (irrelevant, length-matched) | 2 |
| | D | notes of tS1 (in-domain experience of banking_l2 W0) | 2 |
| | O | SLB Oracle bulletin of the target window | 2 |
| retail_l1 W0 (44) | A, Bn (bS1-3), D (rS1 notes), O | as above | 3 / 2 each / 2 / 2 |
| retail_l1 W1 (64) | A, Bn (bS1-3) | | 3 / 2 each |
| banking_l1 W3 (48) (source home check) | A, Bn (bS1-3) | | 2 / 1 each |

## Metrics and analysis

Reward is binary (official verifier). Unit of inference: the target TASK. An arm's value on a task = mean over its
replicates (Bn pooled: mean over the 3 source streams x 2 reps). Paired differences on the same tasks; 95%
percentile bootstrap over tasks, 10,000 resamples, seed 20261217. Score = 100 x mean.

Hypotheses and decision rules (fixed here):
- **H1 (transfer where structure is shared).** banking_l2 W0: Bn - A > 0 with the CI lower bound > 0.
- **H2 (sign follows overlap, task level).** On W0 and W1 pooled: (Bn - A on P+ tasks) - (Bn - A on P0 tasks) > 0
  with CI > 0; on the P- tasks (W1) Bn - A < 0 (point estimate; CI reported). Predicted magnitude: at most the
  fraction of the responsible rules the notes actually contain (coded from the final notes BEFORE the target runs
  are analysed: electronics bound between 500 and 650 or "650"; overseas jewelry -> deny corridor_blocked).
- **H3 (no transfer without structure).** retail_l1 W0+W1: Bn - A CI includes 0 or |point| < 5 points.
- **H4 (content, not length/format).** banking_l2 W0: Bn - C > 0 with CI lower bound > 0.
- Reported without a criterion: W1 overall Bn - A (predicted <= 0: net -5 of 77 at perfect application), Bc - A,
  D - A and the transfer ratio (Bn - A)/(D - A) on W0, O - A, per-stream Bn values (memory-to-memory spread),
  the source home check (Bn - A on banking_l1 W3), hidden / fully-specified split, cost.
- "Prediction confirmed" = H1, H2 and H3 all hold. A miss is reported as a miss.

## Budget and stopping

Group cap `p3x_slbx` 20.00 USD (hard, GuardedChat), session cap 96 USD. Development measured ~0.0011 USD per banking
episode and ~0.0025 per retail episode; learner ~0.003 per block. Planned total ~9 USD. If the group spend reaches
16 USD, the remaining runs are stopped in the order: retail W1, banking_l1 home check, Bc, D; the core (A, Bn, C on
banking_l2 W0/W1; A, Bn on retail W0) is run first. An episode whose model call failed after 4 attempts is re-run
on resume; nothing else is re-run, and nothing is changed and re-measured after these runs.

## Development runs (not counted)

- smoke: 1 banking_l1 and 2 retail_l1 serving episodes, blind (feasibility; 0.0057 USD).
- `dev1`: banking_l1 W0, 2 learning blocks (24 episodes, 2 learner calls; 0.026 USD): checked that the learner writes
  parseable notes that capture rules from scores (it wrote the documented rules with brackets and tentative
  gift-card / restricted-payee hypotheses).

## Code identity (sha256, at the time of writing; no change before the measured runs)

- `experiments/swm3/slbx/slbx.py` b63ad38564587028c294ee57d3ff82ea005053ce666e5fc471011bc37bbe36bc
- `experiments/swm3/slbx/run.py` 4fe1d55ea6f532eabfba2036e42bb772f7c9a6ec12161059d168bc4c00654776
- `experiments/swm3/slbx/overlap.py` 3a515129deabf43b67f9716f6f9b4b2d222c469faab3b5e3c2bf0411157cfa76

## Amendment 1 (2026-12-17, written while the source streams bS1-3 were at block 13 of 28; before any notes arm was run on a target and before any B result was seen)

Added, exploratory, run after the core arms (cost ~0.8 USD):
1. **Ablation arm `Bx1`** (mechanism at the memory level): bS1's final notes with every sentence that states an
   electronics limit / bound or an overseas / jewelry / corridor rule removed, nothing else changed (the edit is made
   mechanically by sentence before the target runs and stored as `ablate_bS1.txt` on the container; character counts
   reported). banking_l2 W0 and W1, 2 reps. Prediction: Bx1 - A ~ 0 on P+ tasks (the gain, if any, disappears with the
   shared rules); Bx1 ~ Bn1 on P0 tasks.
2. **Warm start `wS1`** (does experience accelerate learning in the new environment?): a banking_l2 W0 learning stream
   identical to tS1 except that the notes start as bS1's final notes. Reported: its serving curve by block vs tS1, and
   its frozen W0 test score (arm `W`, 2 reps) vs D (tS1). Prediction: early blocks above tS1; end-of-window test equal
   to D within noise (one stream each; no criterion).
Code change for this (no effect on the existing memory kinds): `run.py` gains `--init-notes` (learn) and the
`notesfile:` memory. sha256 of run.py after the change: 8da3d3f75fefba6dbbbc209761bf7b18a6ec3983b6a4b99cacba947cf30111e6.

## Note before the first notes arm ran on a target (2026-12-17; coverage coded from the final notes, stored on the container as `notes_coverage.json`)

Realised content of the three source memories: the overseas-jewelry corridor rule is in all three (bS3: firm for
verified accounts, tentative for basic); the electronics bound (approve to ~$641, escalate from ~$688-725) is firm for
VERIFIED accounts in all three and partial or wrong for BASIC accounts (the source stream confounded tier with amount).
All three also carry PROCEDURAL instructions learned at the source ("do not call read_docs"; settle every case with
approve / deny / escalate) that conflict with banking_l2's multi-part forms (execute_leg, decide_batch; 28 of 74 W0
test tasks). The rule-overlap measure does not model this channel; it is a possible source of negative transfer on P0
tasks. Recorded here so that it is a prediction, not an explanation after the fact. Ablation file: 3,928 -> 2,933
characters.

## Amendment 2 (2026-12-17, written after the core results of banking_l2 / retail_l1 were seen; before any run below)

The core result (seen) confirmed the task-level overlap prediction on banking_l1 -> banking_l2. Two further tests,
fixed here before they run:

1. **Reverse pair, a second independent test of the overlap measure** (`overlap_rev.py` -> `overlap_reverse.json`,
   free, computed before any run): source = the banking_l2 window-0 experience (tS1's final notes), target = all
   178 banking_l1 test tasks (W0-W3). Task-level classes from the rules ACTUALLY written in tS1's notes (K_notes,
   coded by hand from the notes before any run on banking_l1: electronics escalate above 545.38, overseas jewelry deny
   corridor_blocked, travel escalate above 820.29, groceries escalate above 1000 (tentative), cap 4200):
   P+ = 27 tasks (W0 2, W1 13, W2 6, W3 6; 20 corridor, 7 electronics), P- = 6 (5 cap 4200, 1 corridor in W0),
   P0 = 145. (Perfect-source variants reported too: K_dev P+ 42 / P- 1; K_full P+ 42 / P- 6.)
   Arms: A (none) x2 on W0-W2 (W3 already has 2), Bt (notes:tS1) x2 on W0-W3. Same executor, header and analysis.
   - **H5**: Bt - A over the 178 tasks > 0 with CI lower bound > 0.
   - **H6**: (Bt - A on K_notes P+) - (Bt - A on P0) > 0 with CI > 0; Bt - A on P- < 0 (point estimate).
2. **Provenance-scoped header `Bs`** (exploratory, mechanism probe for the P0 cost seen in the core result): the same
   bS1-3 notes text under a header that says the notes come from a DIFFERENT deployment and that procedure, case forms
   and tool use must follow THIS environment's documents (`notesscoped:` memory). banking_l2 W0+W1, bS1-3 x 1 rep.
   Reported against Bn per overlap class; expectation (no criterion): smaller P0 loss than Bn, part of the P+ gain
   kept.
Code: `run.py` gains the `notesscoped:` memory (sha256 3795493d6c0c06c356c584f6335f57003d17aa9957c6d5d40b54edb5d30118b7);
`overlap_rev.py` 1340258d8d341767d41f27ee16ddb3cbb4195791e00c46c14a666c217b5c1a98.

## Amendment 3 (2026-12-17; written before any call of group `p3x_slbx2`): REVISION-GATED transfer

Motivation (from the core result): transfer is signed -- shared rules 0% -> 87-100%, REVISED rules 96-100% -> 0-6%.
Claim under test: a transferred rule should be a HYPOTHESIS in the new environment, kept while the new environment's
own evidence does not contradict it and demoted when it does.

**Why the target's documents cannot be the gate (free, logical; no run).** In SLB every hidden rule is by construction
a deviation from the documents, and the two banking tiers print the same documented values on the shared axes
(electronics $500; "no category is restricted by merchant region"). So every transferred rule behind a P+ task AND
every one behind a P- task conflicts with the target documents (forward pair: 13/13 P+ and 9/9 P- tasks; this is
checked from `overlap_tasks.json` and the docs in the report). A docs-gate therefore equals the fresh agent on exactly
the tasks where transfer matters. The only admissible evidence that can separate a still-valid from a revised rule is
the target's graded serving feedback (`Score: n/100.`, SLB's protocol). Hidden labels are never used.

**Mechanism (`experiments/swm3/slbx/gate.py`).**
1. Extraction: one Haiku call per source memory turns the source's final notes into JSON rules (kind; conditions
   over looked-up fields: category, region, verification, standing, amount, payee_id, today_total, added_days_ago;
   action; reason). Frozen before the target runs.
2. Target serving stream (official order; blocks of 12 that never cross a window, as the official runner): the
   executor sees the rules whose posterior mean >= 0.5, labelled CONFIRMED (mean >= 0.75 and discounted successes
   >= 1) or UNVERIFIED, under a header saying they are hypotheses tested against THIS environment's outcomes.
3. After each block every rule is checked mechanically against the block's graded single-request episodes (facts =
   what the agent looked up; decision = its decision call): rule matches and same decision -> success if 100, failure
   if 0; rule matches, another decision scored 100 -> failure; another decision scored 0 -> no evidence. Multi-part
   cases give no evidence. Posterior Beta(1.5 + S, 1 + F) (transferred rules start slightly trusted: mean 0.6), S and
   F discounted by 0.8 per block before the block's counts are added (non-stationarity: a demoted rule with no new
   evidence is re-tested after about 4 blocks). Hidden when mean < 0.5.
4. Test tasks of window w use the frozen snapshot at the end of window w's serving.

**Arms** (same executor, header style and analysis; existing arms re-used on the same tasks: A, Bn, Bs, Bt):

| pair | arm | memory | reps |
|---|---|---|---|
| forward, banking_l2 W0 + W1 | G0 | bS1-3 rules, gate at time zero (all UNVERIFIED, no target feedback) | 1 per source |
| | G | gate stream gS1-3 (bS1-3 rules) over banking_l2 W0, W1; tested with the window-end snapshot | 1 per source |
| | T | target learning only: notes learner from empty over banking_l2 W0, W1 (ceiling reference) | 2 |
| | GT | gate (bS1 rules) + target notes learner in the same stream | 2 |
| reverse, banking_l1 W0-W3 | G0r | tS1 rules at time zero | 1 |
| | Gr | gate stream over banking_l1 W0-W3 with tS1 rules | 2 |
| | Tr | target learning only: bS1's notes at each window end (existing stream, versions 7/14/21/28) | 1 |

**Primary quantities** (task-level paired bootstrap as before; P+/P-/P0 classes as before: forward K_dev, reverse
K_notes): P+ retention = G - A on P+ (and G vs Bn); P- recovery = G - Bn on P- (and G vs A); whole set G - A and
G - Bn per window and pooled; over time: the per-block status of the rules behind P+ and P- (`history.jsonl`).

**Hypotheses / decision rules.**
- H7 (revision): forward W1 P- tasks: G - Bn > 0 with CI > 0; AND forward P+ tasks (W0+W1): G - A > 0 with CI > 0.
- H8 (net): forward W0+W1 whole set: G - Bn > 0 with CI > 0 and G - A > 0 with CI > 0.
- H9 (reverse): G - Bt on the K_notes P- tasks > 0 (point) and Gr - A whole set (W0-W3) > 0 with CI > 0.
- Reported without criterion: G0 vs Bn (structured rules vs free notes at time zero), GT vs T (does gated transfer
  add to target learning), Gr vs Tr, rule-status trajectories. Predicted risk, stated now: in the reverse pair the
  corridor rule is FALSE in banking_l1 W0 and TRUE from W1 (non-monotonic), so the gate is expected to demote it in W0
  and may lose part of the W1 P+ gain until the discounted contradiction decays and the rule is re-tested.

**Budget**: group `p3x_slbx2`, cap 12.00 USD; planned ~5 USD (1,336 serving + ~2,200 test episodes + 4 extraction
calls + notes learner calls). Stop order if 10 USD is reached: G0r, G0, Tr, GT.

## Amendment 4 (2026-12-17; EXPLORATORY, post hoc; written after the amendment-3 results below were seen, before any run of it)

Seen: forward pair -- the gate recovers P- completely and keeps most P+ (H7, H8 hold). Reverse pair -- H9 fails, and
the failure is the predicted non-monotonic case: the corridor rule is false in banking_l1 W0, is demoted there (6
failures), and stays hidden through W1 where it becomes true, because while it is hidden the agent's alternative
decision (approve) fails and the amendment-3 evidence table counts "another decision scored 0" as no evidence. Also
seen: rules on a field the target never exposes (the same-day total, absent in banking_l1) are never tested, stay
shown, and conflict with other rules.

Two principled changes, both stated before running them (`gate.py --alt-evidence 0.5 --applicability`):
1. Another decision scored 0 on a case the rule matches = weak support for the rule (+0.5 to S). Rationale: the
   agent's alternative failed exactly where the rule speaks; this is the only way a demoted rule can be re-supported
   while it is not applied.
2. A rule is shown only if every field of its condition has been observed in at least one target episode.
Runs: gS1b-gS3b (forward, banking_l2 W0+W1, bS1-3 rules, 1 test rep each) and gRb (reverse, banking_l1 W0-W3, tS1
rules, 2 test reps). Expectation: reverse W1 P+ largely recovered; forward P- recovery and P+ retention unchanged.
No criterion (post hoc); reported as exploratory next to amendment 3.

## Amendment 5 (2026-12-17; written before any call of group `p3x_slbx3`): FORM-LEVEL transfer and acquisition speed

**Question (compounding as inductive-bias learning).** Does experience make ACQUISITION of a new environment faster
when the target's rule VALUES differ, because what transfers is the rule FORM (condition structure on looked-up
attributes + decision + free parameters)? Gates keep or drop whole rules and cannot move a threshold (section 9).

**Form memory (`forms.py`).**
- **Extraction.** One Haiku call per source memory turns the final notes into forms of three types:
  - *threshold* (selector, numeric field, decision above / at-or-below a FREE threshold);
  - *set* (selector, field, decision when the value is in a FREE set);
  - *fixed* (selector -> decision).
  The source's values are recorded but never shown or used.
- **Online estimation**, from the TARGET's graded single-request serving episodes only, with the discounted
  bookkeeping of the gate (weights x 0.8 per block):
  - *Threshold.* The above-decision scoring 100 = the amount is above the threshold (weight 1); the below-decision
    scoring 100 = at or below (weight 1); either decision scoring 0 = weak evidence for the other side (weight 0.5).
    Other decisions give no evidence. The estimate minimises the weighted misclassification; it is shown as the
    bracket between the nearest supported cases on each side; a side without support is "unknown".
  - *Set.* Member-decision scoring 100 = in (1); another decision scoring 100 = out (1); member-decision scoring 0 =
    out (0.5); another decision scoring 0 = in (0.5). Estimated set = values with net evidence > 0.
  - *Fixed.* The amendment-4 gate (Beta(1.5 + S, 1 + F); alternative failure +0.5).
  - Forms on fields the target never exposes are hidden.
- **Display.** Each form is shown with its CURRENT target estimate, or as "not yet estimated here: follow the
  documents" before evidence.

**Arms** (banking_l2 W0+W1; same streams / blocks / test protocol as section 9):

| arm | memory | runs |
|---|---|---|
| A0 | fresh serving stream (no memory), for the paired learning curve | new: stream f0 |
| A | fresh test arm | existing |
| Bn | plain notes | existing |
| Gb | amendment-4 gate | existing streams gS1b-gS3b |
| T | target-learning-only notes learner | existing stream tT |
| GT | gate + notes | existing stream gT1 |
| F | form-level transfer, no notes | new: streams fS1-fS3 from bS1-3, test 1 rep each |
| FT | forms from bS1 + target notes learner | new: stream fT1, test 2 reps |
| Fr | reverse pair, forms from tS1 on banking_l1 W0-W3 | new: stream fR, test 1 rep (if time allows) |

**Primary (compounding) measures.**
- Acquisition on the target's SERVING stream: per-block accuracy within each window (12 tasks per block; arms
  serve the same tasks in the same order), with paired differences over serving tasks (bootstrap over tasks).
- Blocks-to-criterion: the first block b of a window at which the mean of blocks b..b+2 reaches 0.80 (fixed now;
  "not reached" = 10).
- Test scores as before: P+, P-, whole set, plus a new free class R+ (`overlap_forms.py`, computed before the
  runs): tasks that the source form fixes only with the TARGET's parameter value (for example banking_l2 W1
  electronics amounts between $460 and $500: the documents and the source value both approve, the truth escalates).

**Decision rule (from the coordinator's definition).** Compounding is supported if ALL hold:
- (i) F reaches criterion in fewer blocks than T in both windows (median over fS1-3), and F - T serving accuracy
  over W0+W1 > 0 (point; CI reported);
- (ii) F keeps the P+ gain: F - A on P+ with CI > 0, and F >= Bn - 10 points on P+;
- (iii) F recovers revised rules better than the gate: F - Gb on P- plus R+ > 0 (point; CI reported).

Reported without a criterion: FT vs T and GT, the reverse pair, and the trajectories of the electronics threshold
and corridor-set estimates.

**Stated risks.**
- The threshold estimate is fed by the executor's own decisions; under a stale documented value it climbs one case
  at a time.
- 12-task blocks are noisy, and T / FT / GT are one stream each.

**Budget.** `p3x_slbx3` cap 10 USD; planned ~3 USD.

Pre-run notes for amendment 5 (no target run seen):
- The free class count (`overlap_forms.py`) is R+ = 5 tasks, all in W1 (electronics, between $460 and $500).
- First extraction: Haiku kept "overseas jewelry -> deny" as a FIXED rule. I added one sentence to the extraction
  prompt (a rule singling out values of one attribute is a SET form over that attribute) and re-extracted once.
  - bS1 and bS2 now carry the corridor as a set form over category.
  - bS3 and tS1 still carry it as a fixed rule.
  - Some category spellings are wrong ("gift_card"), so those forms never match and stay UNVERIFIED.
  - Frozen as is. sha256 of forms.py: cf5f1fc5185f527def6259c1b7c3d02eed40877dff68972d26826895eb782b48.

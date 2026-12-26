# search_selfmodel: a process-level self-model of evidence acquisition and search allocation (2026-12-17)

Lens: the generator (Haiku), the verifier and the protocol are the same on every family, so statistics of the
learner's OWN search are shared between training and test families even when no task content is. Question: can a
learner that models its own search (when to buy evidence, repair or restart, how wide to search) do better on new
families, and can it learn that policy from experience? All work is offline: no model calls and no git. The only
sandbox runs were 698 logged programs re-run on all example pairs of their family. Code:
`experiments/swm3/gen/search_selfmodel/`. Count-only outputs are in this folder. Two derived per-proposal tables,
keyed by run and step, stay on the container disk (`$CARC_WORK/analysis/proposal_tree.jsonl`, `pe_all.jsonl`).

## 0. Data actually used, and one finding about the code

* `proposals_tree.py` rebuilds the search tree of all 240 Haiku-only held-out instances (arms A, B, B_noR3, R_exp,
  R_gen; 24 families x 10 instances): 5,239 logical proposals. Each has its wave, the number of examples held at call
  time (taken from the trace path, which matches the calltable's `n_avail` cell by cell), its parent reply (linked by
  message prefix; 3,735 of 3,745 repairs linked; 0 inconsistencies) and whether it was a restart. **The calltable's
  `conv` id is not a conversation id.** With 2 examples held, the five first messages of a wave are byte-identical,
  so the hash-of-first-message key merges five conversations into one.
* **Code fact (`ensemble._first_message`):** with 2 examples, rotating by `slot % 2` and then reversing odd slots
  cancel out. Every slot gets the order [1, 2]. So the docstring's "independent conversations, each shown the
  examples in another order" holds only from 3 examples on. At n = 2 the five calls of wave 1 are i.i.d. samples of one
  prompt.
* `pe_all.py`: for the 32 instances that ended with fewer examples than their family supplies, I re-ran the programs on
  all pairs. All 698 agree with the calltable on the shared prefix.
* Example supply on D24: 16 families have 3 pairs, 5 have only 2 (no third example can ever be bought), 3 have 4-5.
  The learner knows the cap (`obs.demo_cap` = supply), so it never makes a refused request.

## 1. Theory (assumptions -> conclusion)

A1. Per instance, P_succ = P(some call yields a program that is consistent with the held examples and right on the
    test, and it is submitted before the attempt cap) + P(a fallback answer is right).
A2. A process policy π (buy timing, repair or restart, width) changes only WHICH cells (round r, examples held n,
    conversation state) the 20 calls are drawn from. It does not change the generator's per-cell rates p_f(r, n, s).
A3. The rates are extremely heterogeneous across families. In 15 of 24 families no cell has a single good reply
    (~220 calls each). In 13 families no reply is even right on the test.
=> C1. Ceiling of ANY re-allocation: Σ_f [1 - (1 - max_cell p_f)^20] / 24 = **29.2% [14.2, 46.2]** (optimistic: the
    best cells are partly selected), against 20.8% solved by verified programs now (25.4% with fallback). Process
    policy can move at most the ~9 families where the generator sometimes succeeds. Most of those families are
    already solved most of the time.
=> C2. A process self-model is generalisable by construction: the cells are defined by learner-visible process
    variables (n, r, whether the last program reproduced some examples), not by content. Its VALUE, though, is bounded
    by C1 and by how much the rates differ across cells inside a family.
=> C3. To learn the policy from experience, the experience must (i) observe the same cells and (ii) come from a regime
    where the rate ratios between cells match the test regime. Levels need not match, but ratios must.

## 2. Hypotheses, offline tests, verdicts

### H1. Buy all available evidence before deriving (acquisition)

The 3rd example is worth a lot per call, but its value is confounded with the repair round. Evidence:

| contrast (within family, family-clustered 95% CI) | result |
|---|---|
| pooled per-call good (consistent with held examples and right on test): n=2 rounds 1/2/3/4 | 0.83 / 1.00 / 1.31 / 0.32 % |
| same, n=3 rounds 3/4 (after the purchase) | 2.88 [0.77, 6.00] / 1.59 % |
| **diff-in-diff inside the same conversation**: round-3 reply after a failed round 2, with the 3rd example newly added vs not (9 families) | **+5.1 points [-0.45, +12.5]**, 5 up / 1 down |
| round-1 replies with n=3 vs n=2 | not identifiable: all 47 round-1 n=3 replies are restarts carrying an old program (wave 5, selected instances); the +13.6 [+1.6, +26.6] there is selection |
| FE logit over all cells (OR of n=3) | 10.2 [4.8, 42], driven by the selected off-diagonal cells; **not causal** |

Policy simulation (`simulate.py`). Calls are resampled from the same family's logged replies of the right cell, and
the `act()` logic is re-implemented (agreement, lone waits, split buys, wrong answers as constraints, fallback).
Instances are resampled within family to rebuild the pools, then families are bootstrapped. Two models of call
dependence: i.i.d. given (r, n), and Markov-1 on the parent's pass class. Two scenarios for the unobserved cell (a
reply written while already seeing 3 examples in rounds 1-2): S0 = verification only (a 2-example reply judged on 3);
S1 = induction as observed in round-3 repairs with 3 examples. **Calibration of the current policy: Markov 25.4% /
25.7% solved and 12.90 / 12.86 units charged, against 25.4% and 12.90 observed.**

| policy vs current (Markov-1 sim; Δ solve points, Δ charge units of 16) | S0 | S1 |
|---|---|---|
| P1 buy 3 before wave 1 | -0.7 [-1.9, +3.1], +0.12 | +1.0 [-6.0, +6.7], -0.10 |
| P1b buy all (<=5) before wave 1 | -0.6 [-2.1, +3.1], +0.14 | **+2.2 [-6.1, +6.5], -0.21** (7 up / 3 down) |
| P2 buy the 3rd after 1 dry wave | +0.0 [-1.8, +2.9] | -1.7 [-4.3, +2.8] |
| P3 never submit while holding 2 when more exist | +1.0 [-0.7, +0.7] | +0.6 [-0.6, +0.6] |

(Under i.i.d. draws: P1 +0.6 / +2.3, P1b +0.8 / +2.4, P2 -0.4 / +2.2.) **Verdict: real per-call effect, negligible
instance-level effect.** Five reasons:
1. The current rule already gets the 3rd example for the second half of the budget in dry instances.
2. Five families cannot buy one.
3. Families where the 3rd example unlocks success are solved in waves 3-4 anyway.
4. Some families succeed only in rounds 1-2 and lose under S1.
5. A wrong answer and an example both cost 1, and a wrong answer also produces a constraint plus the same purchase.
   So "submit, then buy" costs about the same as "buy, then submit".

### H2. Learned repair-vs-restart (staleness) from learner-visible conversation state

| within family, n=2 (family-clustered) | per-call good | per-call consistent |
|---|---|---|
| fresh round-1 call | 0.83% (10/1200) | 6.4% |
| repair of a program that reproduced 0 examples (90.6% of all repairs) | 0.37% (6/1623); vs fresh **-0.24 [-0.90, +0.32]** | 1.7%; -2.3 [-9.2, +1.9] |
| repair of a program that reproduced >= 1 example | **6.5% (11/169); vs fresh +5.7 [+0.6, +12.4]**, vs zero-pass +6.1 [+0.6, +13.2] | 38%; +35 [+20, +51], 11/0 families |

What decides whether a repair is worth making is not its round number but what the learner sees: whether the last
program reproduced anything. That signal is family-independent and visible to the learner. Simulated policies,
Markov S1, Δ solve:
* A6 (restart a slot whose program reproduced 0 examples): -1.4 [-6.9, +3.9].
* A5 (restart after 3 rounds): -0.8 [-6.9, +2.2].
* A1 (restarts only): -2.2 [-8.6, +2.5].
* A2 (2 rounds, then restart): -2.2 [-6.8, +2.9].
* A3 (10 slots x 2 rounds): -4.6 [-12.9, +1.4].
* A4 (20 slots x 1 round): **-11.2 [-23.1, -2.6]**. It spends the whole budget before the 3rd example can arrive.

Under S0 every restart policy is worse still (A6 -7.1 [-15.4, 0.0]) because fresh conversations lose the 3rd-example
induction. **Verdict: the predictor is real; reallocating on it does not pay.** Zero-pass repairs are only as bad as
fresh calls, not worse, so switching them to restarts gains nothing. The current 5 x 4 allocation is not beaten by any
variant tested, and wide-shallow search is robustly worse. Separately, ranking fallback answers by output vote: +0.0
[-0.3, +0.4]. Fallback alone solves 11 of 61 solved instances; ranking by examples passed is already as good as
voting.

### H3. The policy can be learned from stream experience

Same trace-only estimators on the stream (`f200r_ours`, 25 first exposures) and on the held-out traces:

| quantity | stream first exposures | held-out Haiku arms (240) |
|---|---|---|
| wave-1 per-call new-consistent (lower bound from path) / waves ending directly in a submit or split | 7.3% / 14 of 25 | 2.1% / 16 of 240 |
| wave-2 per-call new-consistent | 22% | 5.9% |
| first VERIFIED submission correct with 2 examples held | 11/12 (92%) | 11/24 (46%) |
| same with 3+ held | 11/13 (85%; 7 of them Opus) | 22/59 (37%) |
| split purchases | 13 (resolved: supply up to 8) | 54 (cap 2-5: mostly end in plurality submits) |
| Haiku waves after a 3rd purchase | 2 instances (escalation takes over after 2 dry waves) | most instances |

**Verdict: mostly not learnable from this stream, for structural reasons rather than lack of data.**
1. The stream logged only traces, not per-call outcomes. The cell rates that matter (n x round x parent pass class)
   are not identifiable from final members. A learner that logs its own per-call (n_held, round, passed, ok) would see
   them.
2. In the stream, two dry waves trigger Opus escalation, so Haiku-with-3-examples is almost never observed. That cell
   carries the 3x per-call effect.
3. Unlimited supply (cap 8) teaches "a split is resolved by buying". On D24, with 2-3 pairs, that is false.
4. Levels differ 3-10x. Accuracy of a verified answer with 2 examples is 92% vs 46% (that is regime difference A3).

The policy the stream would imply is "submit when unanimous with 2, buy on split, keep the defaults". That equals the
baseline, and the baseline is also about the best on held-out (H1 and H2). So the two match, but only trivially: no
learned policy beats the default here.

## 3. Mechanism proposed (implementable; fresh learner = baseline)

`SelfModelLearner(EnsembleCarcLearner)` keeps process counts in the stores, never content. It holds Beta(a, b) per
cell (n_held ∈ {2, 3+}, round ∈ 1..4, conversation state ∈ {fresh, parent 0 pass, parent >= 1 pass}) for "reply
consistent with the held examples", plus Beta counts per (n_held, submission kind) for "submission accepted". All of
these are learner-visible: sandbox pass counts and submission feedback. The counts are updated in `end_round` from the
instance's own work.

Three decisions use posterior means:
* D1, examples before wave 1.
* D2, repair or restart a slot.
* D3, dry waves before buying.

Each maximises EV = P_solve·(16 - E[cost | solved]) - 16·(1 - P_solve). P_solve is computed from the cell rates and
the accuracy of verified answers, with 20 calls left. A decision departs from the baseline only when the posterior
probability of an EV gain > 1 unit exceeds 0.9. With zero counts every decision is the baseline's, so fresh vs
experienced stays the causal contrast. The recurring branch (a stored live member) is untouched because the rule acts
only in waves. It needs per-call logging the current stream lacks. On D24 the offline evidence above says it would
mostly reproduce the baseline.

## 4. Most promising candidate, paid validation, falsifier

Within this lens, the strongest candidate is **P1b: buy all available examples before the first wave** (the
self-model's D1 when it trusts S1). The decisive unknown is S0 vs S1: does a reply written while seeing 3 examples in
round 1 succeed like a round-3 repair with 3 (~2.9%) or like a 2-example reply (~0.9%)?

* Expected effect: solve +1 to +2 points (S1 +2.2 [-6.1, +6.5]; S0 -0.6). Charge -0.2 to +0.1 units. Per-call good
  rate in rounds 1-2 rises from 0.9% to ~2.5% if S1 holds.
* Minimal paid test, a mechanism check rather than a solve-rate test: arm A-P1b, Haiku only, the 19 families with
  >= 3 pairs x 2 replicates = 38 instances x 0.045 = **1.7 USD**. Primary: per-call P(consistent and right) of rounds 1-2
  vs arm A's rounds 1-2 on the same families (0.9%), family-clustered.
* Falsified if that rate is ≤ 1.5% (upper CI below 2.5%). S0 then holds, and acquisition timing has no lever here.
  Even if S1 is confirmed, a solve-rate gain of +2 points needs >1,000 families to detect. **I do not recommend
  spending on it as a generalisation candidate.** Its value is to close the question.

## 5. What would make me wrong

* Within-conversation dependence beyond Markov-1 (e.g. a fresh conversation exploring a new reading) is not modelled.
  The simulator calibrates on the current policy (25.4% vs 25.4%), but it cannot show gains from prompt diversity it
  never saw. The identical-prompt finding (section 0) means some diversity was never tried at n=2.
* S0/S1 may not bracket the truth. A first message showing 3 examples could be better than a round-3 repair. The
  ceiling (29%) bounds that.
* 24 families, ~9 informative. All intervals are wide, and per-family pools have 10 instances.
* Arms are pooled (the A, B and R prompts differ). Arm A alone was not separately simulated.
* A richer stream (ARC-AGI-like families, per-call logs, no escalation shortcut) could make the self-model learnable.
  Even then C1 caps its value at a few points on these families. The binding constraint remains that 13-15 of 24
  families never yield a right program from this generator.

## Cross-examination: the adversary's "EvidenceFirst / seeded CEGIS" claim (+3 to +6 points)

Code: `seeds.py` matches each restart's seed program to the earlier logged proposal it came from. `xexam_cells.py`
holds the cell contrasts. `simulate.py` has new policies EF and EF-b. Outputs: `xexam_cells.txt`,
`sim_evidencefirst.{txt,json}`.

**1. The cell.** I rebuilt the 240 Haiku-only instances. They contain 47 seeded restarts with >= 3 examples held
(wave 5, 10 families), and 6 of them are good (12.8%). The adversary's exact cell is "seed reproduced 2 examples, now
fails the 3rd". In these arms it has only 4 calls (2 good, 2 families). How good a restart is does not depend on its
seed:
* zero-pass seeds: 2/14 good;
* seeds reproducing >= 2 examples: 3/26;
* seeds that are consistent but were judged wrong: 1/13.

The +13.6 [+2.1, +28.0] (my replication of their +13.4) compares against round-1 replies holding 2 examples. That is
the wrong comparator. In the same state, the current learner already repairs the partially passing program with
3 examples and the cell diff. Against that alternative:

| seeded restart (n >= 3) vs ... | within-family diff, family-clustered |
|---|---|
| round-1 n=2 (adversary's comparator) | +13.6 [+2.1, +28.0], 4/0 |
| repair at n >= 3 of a partially passing parent (what P0 does) | **+1.6 [-10.0, +14.3]**, 4 up / 3 down |
| any repair at n >= 3, same instance | **+0.2 [-11.7, +14.9]**, 2 up / 3 down |
| (the repair cell itself vs round-1 n=2) | +9.6 [+4.0, +15.5], 9/1 |

The gain is having 3 examples plus a partially right reading. P0 already gets that through repair; seeding a fresh
conversation adds nothing measurable.

**2. Simulation of EvidenceFirst as specified.** Its three parts:
* buy at once whenever a live program exists and a demo is purchasable (no lone waves);
* after such a purchase, every non-live slot restarts, seeded with the best program;
* abstaining conversations are restarted.

At the cap it submits at once (EF), or uses the current rule (EF-b). Markov-1 simulator, 2-level bootstrap. The
seeded cell is bracketed three ways:
* E0: seeding is worth a post-purchase repair of a partially passing parent;
* E1: the family's own logged seeded restarts;
* E2: E1, backing off to all families' restarts.

| Δ solve vs current, points [95% CI] (Δ charge) | S0 | S1 |
|---|---|---|
| EF, E0 (honest centre) | +0.7 [-1.4, +4.2] (-0.03) | +0.4 [-1.7, +2.4] (+0.02) |
| EF, E1 (selected cell taken at face value) | +2.5 [-0.4, +6.5] (-0.24), 8 up / 0 down | +2.2 [-1.0, +5.1] (-0.20), 6/0 |
| EF, E2 | +2.5 [-0.3, +7.1] | +2.2 [-1.0, +6.0] |
| EF-b, E0 / E1 | +0.7 / +1.9 | +0.7 / +1.0 |

**Verdict.** The truth is between +0.4 and +2.5 points, and nearer the low end. Only under E1, which takes a selected
cell at face value, does the upper CI reach +6. Even then the central estimate is about +2.3, so +3 to +6 is not
supported. The adversary's figure inflates for three reasons:
1. The comparator: what P0 does in the same state is about as good as the seeded restart.
2. The cell exists only in about 10 families, those where Haiku finds a 2-example-consistent reading, and those are
   mostly already solved.
3. Per-call gains shrink at the instance level because success is so uneven across families (C1: ceiling 29%).

EF does reduce wrong answers slightly (charge -0.2 under E1). EvidenceFirst is a reasonable, cheap default, but it is
not a generalisation lever.

**3. Cheapest discriminating paid test** (about 1 USD, about 22 instance-equivalents at 0.045 USD per instance).
Replay matched states rather than full instances. From the logged states where a program consistent with 2 examples
failed the bought 3rd example, use the 10 families that have them. In each state issue two kinds of Haiku call:
(a) the seeded fresh conversation that `_first_message(w, slot, old=seed)` would send; (b) the continued repair that
P0 sends. Make 20 calls per family per arm, 400 calls in all, at ~0.0024 USD per call. Both prompts can be built
from `calls.jsonl`.

Primary measure: per-call P(consistent with the 3 examples and right on the test), (a) minus (b), family-clustered.
* The adversary's +3 to +6 solve needs (a) - (b) >= about +7 points.
* My E0 predicts about 0.
* Decision: >= +7 with the lower CI above 0 confirms EvidenceFirst's mechanism; <= +2 with the upper CI below +7
  refutes it.

A full EF arm (24 families x 2 replicates = 2.16 USD) cannot tell +2 from +4.5 points of solve rate. That would need
more than 1,000 families.

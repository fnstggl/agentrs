# Policy-program synthesis on recorded SLB streams: offline feasibility (2026-12-14)

Hypothesis: knowledge = ONE executable policy program per scenario (`decide(request) -> decision`), proposed by an
LLM, verified by the system against ALL graded experience (a decision that scored 100 must be reproduced, one that
scored 0 must not be returned), repaired from the failing cases until consistent.
Everything here is offline: recorded window-0 streams of `banking_l2`, `retail_l1` (12 each) and `banking_l1` (1);
no environment run. Code: `src/swm2/synth/`, `experiments/swm3/synth/`. Generated programs ran only inside
`swm2.sandbox` in the VM. Cost: 7.76 USD Anthropic (Haiku 5.5 3.40, Opus 5.5 4.36), no DeepSeek.
Numbers: `aggregate.json`, `eval_rows.json`, `ensembles.json`, `step6.json`, `inventory.json`.

## 0. Data

| scenario | streams with serving records + test traces | serving cases / stream | test episodes / stream | executor |
|---|---|---|---|---|
| banking_l2 | 12 (`fix5_*_w0`, `w0b`, `w0c`, `fix6_*_w0`, 3 reps each) + 3 test-only re-tests (`w0b2`) | 100 (35 Hidden) | 74 (35 Hidden, 28 multi-part) | Haiku 5.5 |
| retail_l1 | 12 (same runs) | 79 (34 Hidden) | 44 (20 Hidden, 17 multi-part) | Haiku 5.5 |
| banking_l1 | 1 (`fix6_banking_l1_w0`) | 84 (22 Hidden) | 41 (16 Hidden) | Haiku 5.5 |
| banking_l2, windows 0-4 | 2 arms of `p3x_slb_gen_banking_l2_m1` (snapshots in `_swm_gen_spill`) | 100 per window | (not used) | DeepSeek-flash |

Every serving and test episode has request text, all lookups, the decision calls and the score. All streams of a
scenario serve the SAME requests (100 / 79 distinct texts) and are tested on the SAME frozen test requests (74 / 44),
disjoint from the serving ones. Consequence used below: pooling the test episodes of all streams gives, for EVERY test
request, a decision known to score 100 (74/74, 44/44; banking_l1 41/41 after adding 1995 window-0 test episodes of
older runs) -- a test oracle, used for scoring only.

## 1. Do request texts state the policy?  No.

Over all serving requests of all streams (1200 + 948 + 84 episodes; 100 + 79 + 84 distinct texts): 0 name a reason
code, 0 state a threshold, a roster entry or a required reason, 0 contain normative wording (the only pattern hit is a
customer's own requested "limit of $X"; the only numbers that are not facts of the request are batch totals, item
ids and zip codes). "Fully Specified" requests are those the DOCUMENTS decide, not requests that spell anything out:
in banking_l2 364 of 420 Hidden serving requests use a wording template that also occurs Fully Specified.
Hidden test misses of the recorded runs whose needed rule was stated in an earlier serving text of the stream:
**0 of 202 (banking_l2), 0 of 89 (retail_l1), 0 of 8 (banking_l1)**. "Read the policy from the stream" is not a source.

## 2. Synthesis (one suite = the window-0 serving cases of one stream; pooled = all 12 streams)

| scenario | suite | proposer | programs | consistent | at first proposal | iterations mean / max | residual cases | lines of code | USD / program | wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| banking_l2 | single | Haiku | 46 | 46 | 30 | 1.4 / 4 | 0 | 99 (80-123) | 0.023 | 149 |
| banking_l2 | single | Opus | 4 | 4 | 4 | 1.0 / 1 | 0 | 92 (89-94) | 0.371 | 61 |
| banking_l2 | pooled | Haiku | 5 | 5 | 3 | 1.4 / 2 | 0 | 90 | 0.020 | 108 |
| banking_l2 | pooled | Opus | 1 | 1 | 1 | 1 / 1 | 0 | 89 | 0.353 | 37 |
| retail_l1 | single | Haiku | 42 | 41 | 11 | 2.6 / 8 | 1 | 120 (95-163) | 0.025 | 127 |
| retail_l1 | single | Opus | 4 | 4 | 2 | 1.5 / 2 | 0 | 128 (109-150) | 0.490 | 50 |
| retail_l1 | pooled | Haiku | 5 | 5 | 2 | 2.2 / 4 | 0 | 121 | 0.023 | 96 |
| retail_l1 | pooled | Opus | 1 | 1 | 0 | 2 / 2 | 0 | 129 | 0.565 | 53 |
| banking_l1 | single | Haiku | 5 | 5 | 5 | 1.0 / 1 | 0 | 51 | 0.010 | 50 |

Programs are the documented policy with named constants edited (e.g. `CATEGORY_LIMITS`, a daily cap, a closed
category x region corridor, a minimum amount for new-payee review) and one decision function reused for single
requests, ranked alternatives and batch lines (`examples/`). A program naming an identifier that occurs in one request
only is rejected mechanically; none of the final programs does.

## 3. Offline evaluation on the recorded test episodes (facts as recorded in the program's own stream)

Share of test requests where the program returns a decision known to score 100 (oracle), next to what the live system
scored on the same episodes. Mean over streams (minimum stream; minimum single program).

| scenario | proposer | streams / programs | program Hidden | live Hidden | program FS | live FS | Hidden single-part: program / live | Hidden multi-part: program / live |
|---|---|---|---|---|---|---|---|---|
| banking_l2 | Haiku | 12 / 46 | **97.3** (88.6; 77.1) | 51.9 (8.6) | 99.0 (95.7; 89.7) | 88.0 | 96.6 / 58.3 | 98.0 / 46.5 |
| retail_l1 | Haiku | 12 / 42 | **98.8** (98.0; 95.0) | 62.9 (20.0) | 97.5 (94.2; 87.5) | 97.9 | 95.3 / 100.0 | 99.7 / 53.6 |
| banking_l1 | Haiku | 1 / 5 | **90.0** (-; 75.0) | 50.0 | 100.0 | 100.0 | 90.0 / 50.0 | - |
| banking_l2, the 4 Opus suites | Haiku | 4 / 18 | 95.7 (88.6; 80.0) | 49.3 | 98.8 | 81.4 | 94.8 / 48.4 | 96.5 / 50.0 |
| banking_l2, the 4 Opus suites | Opus | 4 / 4 | 98.6 (94.3) | 49.3 | 98.1 | 81.4 | 98.5 / 48.4 | 98.7 / 50.0 |
| retail_l1, the 4 Opus suites | Haiku | 4 / 18 | 98.8 (98.0; 95.0) | 68.8 | 96.7 | 97.9 | 96.2 / 100.0 | 99.5 / 60.9 |
| retail_l1, the 4 Opus suites | Opus | 4 / 4 | 97.5 (95.0) | 68.8 | 100.0 | 97.9 | 87.5 / 100.0 | 100.0 / 60.9 |

Hidden >= 90: banking_l2 42 of 46 Haiku programs (every program of 9 of the 12 streams; the live system: 1 of 12
streams), retail_l1 42 of 42 (live: 4 of 12). The stream on which the live system scored Hidden 8.6 gives 88.6 (Haiku
mean) / 100 (Opus). With the lookups of all streams united ("merged facts") the numbers are the same within 0.2 points
(retail Opus 93.8): the recorded lookups were sufficient.

Per-stream proxy as specified (only the stream's own graded test decision), Haiku, Hidden test episodes:

| scenario | known-correct episodes / stream | program returns the same decision | known-wrong episodes / stream | program returns another decision | ... and that one is right (oracle) |
|---|---|---|---|---|---|
| banking_l2 | 18.5 | 98.2 | 16.5 | 97.4 | 95.2 |
| retail_l1 | 13.2 | 97.5 | 6.8 | 100.0 | 99.8 |
| banking_l1 | 8 | 100.0 | 8 | 95.0 | 80.0 |

(Fully Specified: same decision on 99.3 / 97.4 / 100 of the known-correct episodes. Single-part vs multi-part,
banking_l2: 99.3 / 98.5 same; 95.5 / 99.4 different on known-wrong.)

What this shows: from the experience one live window already contained, a program consistent with it reproduces the
right decision, arguments included, on unseen requests of the same window. What it cannot show: (a) the oracle is "a
decision that scored 100 in some recorded episode" -- an output outside it is counted wrong (lower bound) and the
grader may look at more than the decision call; (b) the experience was produced by the OLD system's executor and
exploration; a program-driven system generates other experience (see the learning curve); (c) executing the
decision by code in the environment, lookups driven by the program, latency, the fallback to the model; (d) windows
after a policy change (step 6 is a consistency check only); (e) whether the proposer models know this benchmark;
(f) the 12 streams share their requests: they are 12 samples of decisions, not of requests.

Learning curve (Haiku, 1 program per suite, the first N serving cases of the three `fix6` streams):

| scenario | N=10 | N=20 | N=40 | N=70 | all |
|---|---|---|---|---|---|
| banking_l2 Hidden mean (min) | 25.7 (22.9) | 65.7 (57.1) | 72.4 (62.9) | 93.3 (85.7) | 97.3 |
| banking_l2 FS mean (min) | 76.9 (71.8) | 81.2 (71.8) | 86.3 (79.5) | 98.3 (97.4) | 99.0 |
| retail_l1 Hidden mean (min) | 56.7 (20.0) | 66.7 (20.0) | 71.7 (20.0) | 96.7 (95.0) | 98.8 |
| retail_l1 FS mean (min) | 95.8 (87.5) | 88.9 (75.0) | 97.2 (91.7) | 98.6 (95.8) | 97.5 |

Early programs are unreliable and can be worse than following the documents (FS 72-82 at N <= 20): a single program
must not be enforced before the ensemble agrees.

## 4. Pooled experience (all 12 streams of a scenario in one suite)

| scenario | proposer | program Hidden | program FS |
|---|---|---|---|
| banking_l2 | Haiku (5) | 100.0 (all five) | 100.0 |
| banking_l2 | Opus (1) | 100.0 | 100.0 |
| retail_l1 | Haiku (5) | 99.0 (min 95.0) | 97.5 (min 95.8) |
| retail_l1 | Opus (1) | 100.0 | 100.0 |

Single streams are already at 97-99, so with a full window neither exploration coverage nor the hypothesis language
is the bottleneck; what the live system lacked was a learner that fits all cases at once. The remaining single-stream
misses (55 of 3774 Haiku program x test request pairs in banking_l2) are intervals the stream left open -- a limit placed
between the nearest graded amounts on the wrong side of the test amount, the precedence of two checks never seen
together (closed corridor vs daily cap vs ranked alternatives) -- and no fact that was never looked up; pooling closes
them. retail_l1: 20 of the 40 misses are ONE request whose wording ("could you exchange ... I'd like the variant ...")
the programs' keyword parsing reads as a return, 9 are a refusal when the product lookup is absent from the episode.

## 5. Ensembles (3-5 Haiku programs per suite, different case order; test requests x suites)

| scenario | suite | test requests | unanimous | right when unanimous | split | plurality right when split | plurality vote right | single member right |
|---|---|---|---|---|---|---|---|---|
| banking_l2 | single (12 ensembles) | 888 | 852 (95.9%) | 99.9 | 36 (25 Hidden) | 69.5 | 98.6 | 98.2 |
| retail_l1 | single (12) | 528 | 501 (94.9%) | 99.8 | 27 (9 Hidden) | 92.6 | 99.4 | 98.1 |
| banking_l1 | single (1) | 41 | 33 (80.5%) | 100.0 | 8 (8 Hidden) | 100.0 | 100.0 | 96.1 |
| banking_l2 | pooled | 74 | 74 | 100.0 | 0 | - | 100.0 | 100.0 |
| retail_l1 | pooled | 44 | 42 | 100.0 | 2 | 50.0 | 97.7 | 98.2 |

Agreement predicts correctness (99.8-100 when unanimous, 50-93 when split) and nearly every error sits in the 4-5 %
of requests where the programs disagree: disagreement is usable both as the confidence gate and as the exploration
target.

## 6. Policy change (banking_l2 windows 0 and 1 of the DeepSeek run, two arms pooled; 100 + 100 cases)

The documents are identical in both windows. P0 (consistent with window 0) fails on 11 of the 100 window-1 cases;
P1 (consistent with window 1) fails on 10 window-0 cases (by the programs' constants the electronics limit went from
about 650 to about 450, among smaller shifts). The combined suite is NOT unsatisfiable for a time-blind program:
three of three syntheses became consistent, but only after 3 / 5 / 8 iterations (first proposals fail 9-17 cases
against 0-3 on one window) and by inventing per-merchant limits (3-6 merchant ids in the program, 0 in P0 / P1;
`examples/banking_l2_two_windows_time_blind_haiku.py`). Split scan with "P0 before position tau, P1 from tau on":
0 failures exactly when the split is placed after stream position 96 to 102 (true boundary: after 100), 11 / 10
failures without a split. A change point is found
mechanically, but the signal is "the old program fails on new cases and a split is cheaper than special cases", not
unsatisfiability: an unrestricted program language can always absorb a change with rosters.

## Proposer

Haiku 5.5 (adaptive reasoning, ~25-35k output tokens, 2-2.5 minutes, 0.02 USD) is as good as Opus 5.5 (0.35-0.55 USD,
1 minute) on the same suites; five Haiku programs cost a quarter of one Opus program and give the agreement signal.

## Reading for a live build: GO

Build first: (1) suite + sandboxed checker + synthesis loop on the live case table (this code), re-synthesis every
~10 graded cases with 5 Haiku programs; (2) the decision is carried out by code only when the ensemble is unanimous,
otherwise the executor decides, preferring a decision some program proposes that has not failed on that request type
(this is the exploration); (3) the program's lookups are executed by the system so that facts are complete;
(4) change detection by failures of the current ensemble on new cases plus the split scan; a bound on rosters.
Not verified: any live score; early-window behaviour (N < 40 is weak); the parsing of free-text requests by program
code (one retail request); the reserved scenarios; levels with longer rule chains.

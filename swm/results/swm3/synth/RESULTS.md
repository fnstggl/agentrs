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

---

# LIVE: arm R3P (2026-12-14), run ids `p3x_slb_synth_*`

Pre-registration with five dated notes: `results/swm3/slb/p3x_slb_synth_PREREG.md`. Code: `src/swm2/synth/live.py`
(suite, ensemble guard, gate, split exploration, change-point scan, flush), `core/system.py` (`SWMConfig.synth*`),
`experiments/swm3/slb/run.py` (`--fake-executor`, `--shuffle`, row field `synth`), `experiments/swm3/synth/
{run_live.sh, run_live_cont.sh, retest_live.sh, report_live.py, fast_build.py, fast_report.py}`; tests
`tests/swm2/learner/test_synth_live.py` (11). All numbers are window 0 of development scenarios whose test sets were
seen before; executor and proposer claude-haiku-5-5. Status at the top: (a) and (b) done, the fast check done,
**(c) NOT run** (bar not met), `R3Pb` for banking_l2 in the last table.

## L0. Every run of this round (nothing dropped)

| run | code | what | status |
|---|---|---|---|
| `plumb` | first | no model, 6 + 4 tasks | plumbing only (directory deleted) |
| `fx_banking_l2_s1`, `fx_retail_l1_s1/s2/s3` | first (285c03815) | zero-cost loop | complete |
| `fx_banking_l2_s2`, `_s3` | first | zero-cost loop | serving complete (Hidden 34.3 / 34.3); test ABANDONED by me at 15 / 21 of 74 tasks (Hidden 46.7 / 47.6): 39 / 34 system calls rejected for a wrong argument name |
| `fx2_banking_l2_s2/s3/s4` | + tool schemas to the proposer, schema check, rejected call = known-wrong (made after seeing the two runs above) | zero-cost loop | complete |
| `r0_<scenario>_w0` (3) | - | plain agent (arm P0), one stream each | complete |
| `retail_l1_w0` | registered arm with skills | live | ABANDONED by me at 5 / 4 / 5 served requests (skill acquisition took minutes per request on the loaded VM); nothing decided by a program |
| `retail_l1_w0ns`, `banking_l2_w0ns`, `banking_l1_w0ns` | no skills component | live R3P, 3 streams each | complete: the registered headline |
| `banking_l1_w0nsf` | + end-of-window flush (after seeing `banking_l1_w0ns`) | the one allowed re-run | complete |
| `fast_banking_l2_w0`, `fast_retail_l1_w0` | gate open, offline programs | fast live check, test only | complete |
| `banking_l2_w0ns_b` | `synth_support_min=0` | secondary arm R3Pb, test only (registered before any live test result) | see L5 |

## L1. Fast live check: the OFFLINE ensembles decide live test tasks (environment-graded)

| stream (fix6) | graded Hidden | graded FS | offline prediction H / FS | rule-based system live Hidden | plain Haiku H / FS |
|---|---|---|---|---|---|
| banking_l2 r1 | 94.3 (35) | 100.0 (39) | 94.3 / 100.0 | 71.4 | 0.0 / 89.7 |
| banking_l2 r2 | 100.0 | 100.0 | 100.0 / 100.0 | 42.9 | |
| banking_l2 r3 | 100.0 | 100.0 | 100.0 / 100.0 | 74.3 | |
| retail_l1 r1 | 100.0 (20) | 95.8 (24) | 100.0 / 95.8 | 70.0 | 5.0 / 100.0 |
| retail_l1 r2 | 95.0 | 100.0 | 100.0 / 100.0 | 100.0 | |
| retail_l1 r3 | 100.0 | 100.0 | 100.0 / 100.0 | 85.0 | |

354 test tasks: 348 decided unanimously, 6 by plurality, 0 by the model. Oracle "right" but graded 0: **1** (retail
r2, a Hidden task): the system made the right return, then the EXECUTOR closed with `finish(decision="refuse", ...)`;
the closing payload is graded. Oracle "wrong" but graded 100: 0. No miss came from facts gathered differently.
Consequence: "the model only confirms" is not safe; `synth_close` (the system makes the closing call) is implemented,
off in every run here, not measured. Cost 0.58 USD.

## L2. Zero-cost loop (scripted executor, real environment / verifier / proposer; the system generates its experience)

| scenario | code | test Hidden per stream | test FS | unanimous test decisions right |
|---|---|---|---|---|
| retail_l1 | first | 100.0 / 100.0 / 100.0 | 87.5 / 91.7 / 87.5 | 120 of 120 |
| banking_l2 | first | 91.4 (s1); s2, s3 abandoned at 46.7 (15 tasks) / 47.6 (21 tasks) | 94.9 (s1) | 69 of 69 (s1) |
| banking_l2 | after the fix | 82.9 / 91.4 / 82.9 | 100.0 / 94.9 / 100.0 | 201 of 201 |

Hidden misses of the complete banking streams are all requests the support gate handed to the scripted executor.
(Unanimous test decisions over the seven complete streams: 120 + 69 + 201 = 390, all graded 100.)

## L3. Live R3P, self-generated experience, window 0 (the registered headline)

| scenario | R3P test Hidden per stream (MIN; mean) | R3P test FS | rule-based system Hidden (frozen, not re-run) | plain Haiku H / FS (1 stream) |
|---|---|---|---|---|
| banking_l2 | 94.3 / 88.6 / 94.3 (88.6; 92.4) | 100.0 / 100.0 / 100.0 | 71.4 / 42.9 / 74.3 | 0.0 / 89.7 |
| retail_l1 | 95.0 / 80.0 / 100.0 (80.0; 91.7) | 100.0 / 95.8 / 100.0 | 70.0 / 100.0 / 85.0 | 5.0 / 100.0 |
| banking_l1, first set | 100.0 / 0.0 / 0.0 (0.0; 33.3) | 100.0 / 92.0 / 92.0 | 50.0 | 0.0 / 92.0 |
| banking_l1, re-run with the flush | 100.0 / 100.0 / 93.8 (93.8; 97.9) | 100.0 / 96.0 / 100.0 | | |

Continuation bar (all three streams >= 90 Hidden on banking_l2 AND retail_l1): **not met** (88.6, 80.0). (c) was not
run; no number for later windows / policy changes exists. Published rows (banking_l2 70.4, retail_l1 80.0) are
other models and a method interface without tools or code execution: not comparable, and these are window 0 only.

Test decisions by source (n, % graded 100), three streams pooled:

| scenario | program-unanimous | program-split (plurality, low-confidence) | model (unanimous, unsupported signature) |
|---|---|---|---|
| banking_l2 | 211, 100.0 | 5, 60.0 | 6, 0.0 |
| retail_l1 | 110, 100.0 | 22, 72.7 | 0 |
| banking_l1 re-run | 107, 99.1 | 16, 93.8 | 0 |

Knowledge-action gap as defined (system chose a program decision that is not the final decision): 0 in every run;
the closing-call contradiction of L1 is outside that definition and is the real residual gap.
Serving Hidden by block of 12, banking_l2: 20/17/20/67/80/100/100/100/100, 0/17/0/33/20/100/100/100/100,
0/0/20/33/60/100/75/100/100; retail_l1: 25/40/13/67/100/100/67, 50/40/25/100/100/100/67, 25/20/38/67/100/100/100.
Early window (served requests 1-36, all categories): banking_l2 R3P 61.1 / 55.6 / 55.6 vs plain 50.0; retail_l1 63.9 /
69.4 / 66.7 vs 58.3; banking_l1 75.0 / 69.4 / 66.7 vs 75.0 -- on banking_l1 two of three streams are BELOW the plain
stream by 2 and 3 requests (one of them in each a split the system executed that scored 0; the rest are the model's
own decisions; one plain stream, so run-to-run noise is not separated). "Never worse early" is therefore not shown.
Synthesis: 8-17 rounds per stream, 0.12-0.42 USD per stream; about a third of member checks needed no model call.

## L4. Defects found live

1. No end-of-window re-synthesis (banking_l1 streams 2, 3 froze with 0 / 2 survivors): fixed (`live.flush`), re-run above.
2. FALSE CHANGE POINTS inside window 0, where no policy changes: accepted in `retail_l1_w0ns` stream 2 (at 76 cases,
   split after case 73: the new segment had 3 cases) and in `banking_l1_w0ns` stream 2 (split after case 23). The
   retail one is the stream with Hidden 80.0: its ensemble then only had to fit the last few cases and split on 9 test
   tasks (4 Hidden, all lost). The acceptance rule (zero-failure split, new program fails >= 1 earlier case, >= 3 new
   cases, >= 3 members) is too weak. NOT fixed, NOT re-run. The change-point mechanism is unit-tested on a synthetic
   threshold move only and has no live evidence in its favour.
3. Closing call (L1). 4. Splits are where test points are lost (retail 22 splits, 6 wrong; banking_l2 5, 2 wrong).
5. The support condition costs banking_l2 two Hidden tasks per stream (see L5).

## L5. Secondary arm R3Pb (banking_l2, same snapshots, unanimity decides without the support condition)

| stream | R3P (registered gate) Hidden / FS | R3Pb Hidden / FS |
|---|---|---|
| banking_l2 r1 | 94.3 / 100.0 | 100.0 / 100.0 |
| banking_l2 r2 | 88.6 / 100.0 | 94.3 / 100.0 |
| banking_l2 r3 | 94.3 / 100.0 | 100.0 / 100.0 |

All 6 requests the support condition had handed to the model were decided right by the unanimous ensemble (MIN 94.3,
mean 98.1). Secondary, test-only, same snapshots; retail_l1 and banking_l1 had no such request, so R3Pb would be
identical there by construction and was not run. Not measured: R3Pb on a stream that learns with it.

## L6. Reading

Supported by environment-graded evidence: (1) offline program scores transfer to live execution (353 of 354); (2) a
system that generates its own experience reaches unanimous decisions that are right 427 of 428 times at test
(live) / 390 of 390 (scripted executor), against plain Haiku Hidden 0-5 and the rule system's 43-100;
(3) per-stream live Hidden 80-100, MIN below the 90 bar on two of three scenarios with the registered gate.
Not supported / open: policy changes (nothing run; the change detector produced two false positives inside window 0);
"never worse than plain early" (not shown on banking_l1); skills integration (arm ran without the skills component;
lookups and decisions are executed directly); closing call; a second model. Anthropic spend of the round: 8.31 USD
of 25; no DeepSeek call. Targeted VM tests: 170 passed, 2 xfailed before the flush test was added (160 + 10 new);
`test_synth_live.py` alone 11 passed after it; the three directories were not re-run after the last two commits.
DeepSeek-flash confirmation, not run:
`PROVIDER=deepseek MODEL=ds-flash experiments/swm3/synth/run_live.sh banking_l2 p3x_slb_synth_ds_banking_l2_w0 3 1.00 0.30 --no-skills`

---

# L7. Hardening before the all-window run (2026-12-14, second engineer; run ids `p3x_slb_synth_*`, development)

Code: commits b3a55d240, 29e8c0d54, 57bf5df00, 8b234a520, e13bd0f41. Unit tests
`tests/swm2/learner/test_synth_live.py`: 16. Everything below is window 0 of development scenarios (test sets seen
before) or recorded streams; one stream or three, as stated. Pre-registration of what follows: `p3x_slb_synth_PREREG.md`,
section `p3x_slb_synth2`.

## L7.0 Every run of this round (nothing dropped)

| run | what | status |
|---|---|---|
| `fast_retail_l1_w0_c` | test-only: fast-check retail snapshots with `synth_close` (+ support 0), 132 tasks | complete |
| `sel_retail_l1_w0` | copies of the three `retail_l1_w0ns` systems: selection (`synth_folds=5`) + flush, new snapshots, test with support 0 + close | complete |
| `cp_check w0` | no model: change-point rule on the nine recorded window-0 streams | complete |
| `cp_check two --pooled` | no model: step-6 programs on the pooled two-window data | complete |
| `cp_two` (v1) | replay of the recorded two-window banking_l2 stream (arm R2BS) through the learning code; change considered only when < 3 programs survive | complete: change NOT found |
| `cp_two` (v2) | + anchors (also "survived 12 cases"), three anchored members | ABANDONED by me at case 119 of 200 for cost (0.31 USD in 19 cases after the boundary); one member had voted (split after 96) |
| `cp_two_v3` | + five anchored members, proposer budget | ABANDONED by me at case 137: programs that had absorbed the first new cases became anchors (drift), votes 2 of 5 |
| `cp_two_v4` | anchors = snapshot programs only | ABANDONED by me at case 136: change accepted at case 126 (split after 96, 4 votes, provisional), reverted at 136 -- the provisional check compared against programs that had absorbed the new cases instead of the anchors (defect), window 10 |
| `cp_two_v5` | provisional check against the anchors, window 15, firm evidence after a revert: the code of the all-window run | see L7.2 |
| `sk_retail_l1`, `nsk_retail_l1` | 30 served requests, one stream each, skills component on / off | complete |
| `e2e_retail_l1_w0` | one stream, window 0 + test, the hardened arm with skills (code of 29e8c0d54: before the blocker accounting, the budget rule and snapshot-only anchors) | complete |

Not run for cost: the selection re-test on the banking_l2 snapshots (5 splits there; its support-condition numbers
are L5), a proposer replay of the nine window-0 streams, a banking_l2 end-to-end stream.

## L7.1 Closing call (test-only, same snapshots: the fast-check retail ensembles)

| | executed writes followed by a closing call | closing payload contradicting the decision | Hidden per stream | FS per stream |
|---|---|---|---|---|
| before (`fast_retail_l1_w0`) | 12, closed by the executor | 2 (one of them the task's only fault: graded 0) | 100 / 95 / 100 | 95.8 / 100 / 100 |
| `synth_close` (`fast_retail_l1_w0_c`) | 7, closed by the system (`finish({})`) | 0 | 100 / 100 / 100 | 95.8 / 100 / 100 |

The hold-once path (executor's own decision, contradicting closing payload) did not fire in 132 tasks; it is covered
by the unit test only. The remaining graded-0 task is a wrong program decision (same task in both runs). Executor
turns on executed tasks 7.75 -> 7.27. Banking closes with `finish({})` in 100 % of the recorded cases: not re-run.

## L7.2 Change points

Recorded evidence that fixed the numbers: the two false splits of window 0 (`retail_l1_w0ns` r2 at 76 cases,
`banking_l1_w0ns` r2 at 56) had old programs failing 1 and 1-2 cases, a 3-case new segment in the first, and in both
ONE of the five old programs consistent with the whole stream; on the recorded real change the window-0 programs
fail 10-11 of the 100 window-1 cases (pooled; first failures at cases 102, 111, 113). Rule: see the prereg section.

* Nine recorded window-0 streams, no model (`cp_check_w0.json`): a change point was considered in 2 of 138 recorded
  rounds (the two above). Rebuilt at those rounds, the present rule refuses both without a proposer call (old
  programs fail [1,1,1,0,1] and [0,2,2,1,2] cases: thin). The other seven streams never reach the condition under
  which window 0 considers a change (fewer than 3 consistent programs, no anchor). This is a check of the evidence
  thresholds on the recorded programs, NOT a replay with a fresh proposer; the one fresh window-0 stream run with
  the change code (`e2e_retail_l1_w0`) accepted no split.
* Pooled two-window data, no model (`cp_check_two_pooled.json`): the three step-6 window-0 programs fail 0 / 0 / 0
  window-0 cases and 11 / 11 / 10 window-1 cases; the evidence thresholds (3 failures, 8 cases) are met from case
  114 / 112 / 114 on.
* Replay through the live learning code, one arm (R2BS) as the stream, true boundary after case 100:
  v1 (change considered only when < 3 programs survive): NO change found in 100 window-1 cases; the ensemble
  absorbed every new case time-blind (>= 3 programs consistent after 99 of 100 cases, 0.48 USD). This is the registered
  mechanism of the first round: it would not have found this change. v2, v3: abandoned (table). v4: below.

## L7.3 Splits at test (test-only re-runs on the three `retail_l1_w0ns` systems; r2 is the stream with the false change)

| stream | before (R3P as registered): splits, right | after (support 0, close, selection with 5 folds, weighted vote): splits, right | Hidden before -> after | FS |
|---|---|---|---|---|
| r1 | 7, 6 | 9, 9 | 95.0 -> 100.0 | 100.0 -> 100.0 |
| r3 | 6, 6 | 3, 3 | 100.0 -> 100.0 | 100.0 -> 100.0 |
| r2 (new segment of 6 cases: selection not applicable, nothing changed) | 9, 4 | 9, 4 | 80.0 -> 80.0 | 95.8 -> 95.8 |

Selection: 3 of 5 fold candidates per stream reached consistency on their training folds (held-out right 16/16,
15/16, 14/16 and 16/16, 15/16; one more scored 13/16 and could not be repaired); kept = those + the old members
with the neutral score 0.5 (snapshots of the earlier code carry no validation record). Cost 0.14 / 0.20 USD per
stream. Reading: the NUMBER of splits did not fall (13 -> 12 over the two streams); all 12 remaining splits were
decided right (12 of 13 before). Two streams, one test set: no claim beyond that. The stream that lost its points
to the false change is not repaired by anything test-only. For the all-window run the selection uses 3 folds (cost).
Support condition: dropped (L5: banking_l2 94.3 / 88.6 / 94.3 -> 100 / 94.3 / 100 on the same snapshots; retail and
banking_l1 had no request it applied to). banking_l2 selection re-test: not run (cost).

## L7.4 Early window

From the serving rows of the nine `*_w0ns` streams, requests with 10-39 graded cases where the five programs were
unanimous and the gate still left the decision to the model (`gate_n`):

| scenario | ensemble = model: model right / wrong | ensemble != model: model right / wrong |
|---|---|---|
| retail_l1 | 49 / 0 | 0 / 25 |
| banking_l2 | 35 / 4 | 0 / 21 |
| banking_l1 | 33 / 7 | 4 / 8 |

When a unanimous ensemble disagreed with the model at 10-39 cases the model was wrong in 54 of 58 requests (what the
ensemble's decision would have scored is not known; it cannot be worse than 0 on those 54 and loses at most the 4).
Hence `synth_serve_min=10`. Below 10 cases there is no such data: the model decides, the programs compiled from the
documents after request 1 (`synth_first=1`) only vote for the record (`model_agrees`). Measured so far on ONE fresh
stream (`e2e_retail_l1_w0`): served requests 1-10: 80 % (plain stream 70 %), 1-36: 83.3 % (plain 58.3 %; the three
earlier R3P streams 63.9 / 69.4 / 66.7). The registered check is in the all-window run (three streams per scenario).

## L7.5 Skills component

retail_l1, window 0, first 30 served requests, one stream each, same code and VM state (load average 2-3, the other
agent's test processes running):

| | seconds per request (max) | executor tool calls per request (last 10) | executor USD per request | skill synthesis USD per request | skill calls (succeeded) | score |
|---|---|---|---|---|---|---|
| skills on (`sk_retail_l1`) | 13.1 (63) | 5.17 (4.6) | 0.00115 | 0.00015 | 26 (26), one gather skill trusted | 24 of 30 |
| skills off (`nsk_retail_l1`) | 12.0 (57) | 7.83 (7.6) | 0.00143 | 0 | 0 | 26 of 30 |

Speed is acceptable now (the minutes per request of the first round are gone with the ledger fix and the lower
load). Tool calls -34 %, executor cost -20 %; the two-request difference in score is one stream of 30 against one
(more splits handed to the model in the first: 9 against 5) and is not attributable. Only a GATHER skill was acquired
in 30 / 79 requests; a compiled ACT skill writing through the program guard has not occurred live. The end-to-end
stream with skills (`e2e_retail_l1_w0`): test Hidden 100.0 (20), FS 100.0 (24); 36 unanimous decisions and 8 splits,
all right; no change point accepted; executor 0.0011 USD per task, proposer 0.28 USD for the window (0.07 of it
the selection). Admission (`record.L2_MIN_INSTANCES`), sandbox and evidence classes: untouched.

(L7.2, continued) v5 = the code of the all-window run (`cp_check_two_v5.json`; five programs consistent with window 0
as anchors, proposer budget on, 0.35 USD assumed spent on window 0): the window-0 anchors fail 1 case each at case
103, 2-3 at case 114, 3-4 at case 134. Votes for a split: 0 (103, 111), 2 (114, 124; positions 96, 100), 5 of 5 at
case 134 (positions 96, 96, 96, 96, 100; split programs add 0 conditions to their anchors, the three surviving
no-split programs add 3, 2, 2). ACCEPTED at case 134 with the split after case 96 (true boundary: after 100), as
provisional (3 failures); not reverted; confirmed at case 197. The round at 124 was skipped as a full round by the
budget rule, so the acceptance came one regular round later than the evidence allowed (about case 126 in v4). At
case 200 five programs are consistent with the new segment; they fail 11 / 8 / 8 / 8 / 11 of the 100 window-0 cases,
i.e. they are programs of the new policy, not time-blind ones. During the 34 cases before the acceptance >= 3
programs were consistent after 32 (they absorb the new cases with added conditions). Proposer cost of window 1:
0.39 USD, 51 calls in all. ONE real change, a stream produced by another system and another executor model, the
ensemble started from offline programs: this shows the mechanism can find a change, not how often it does.
What was changed after seeing replay rows, in order: the trigger (v1 -> v2), five anchors + budget (v2 -> v3),
snapshot-only anchors (v3 -> v4), the provisional check against anchors + window 15 + firm evidence after a revert
(v4 -> v5). Every one of these was made on this single recorded stream.

---

# L8. The registered all-window run `p3x_slb_synth2_*` (2026-12-14; prereg section `p3x_slb_synth2`; code 7b9e2fb28, unchanged after launch)

Status first: **banking_l2: 2 of 3 streams complete through all 5 windows; stream 1 has windows 0-2 only.
retail_l1: NO stream complete -- windows 0-1 for two streams, window 2 for one, window 0 for the third; all three
stopped at the registered 3.70 USD cap.** Nothing was re-run; stream 1 of banking_l2 was resumed from its checkpoint
(9 resumes in all, API errors and refusals). Executor and proposer claude-haiku-5-5, skills component on.
Spend of the run 20.9 USD (banking_l2 8.5, retail_l1 12.3); round total 24.55 of 30. Files: `synth2_report.json` in
each run directory. Targeted VM tests at the launch code: 176 passed, 2 xfailed.

## L8.0 Runs

| run | status |
|---|---|
| first invocation of `run_synth2.sh` at 0e9e664a1 | stopped in the launcher's name check before any call (0 USD); check widened, relaunched |
| `p3x_slb_synth2_banking_l2` r2, r3 | complete: 500 served, 387 test tasks each |
| `p3x_slb_synth2_banking_l2` r1 | INCOMPLETE: 320 served (stopped at request 321, executor call refused by the API in 5 consecutive restarts, category `reasoning_extraction`; the same had happened at request 166 and cleared on a later restart); windows 0-2 tested (227 tasks, plus 3 rows of window 3 written before the stop) |
| `p3x_slb_synth2_retail_l1` r1 / r2 / r3 | INCOMPLETE at the cost cap: 248 / 368 / 161 of 720 served; windows 0-1 / 0-2 / 0 tested (108 / 172 / 44 tasks; 324 rows) |

## L8.1 banking_l2, test Hidden / FS per window (stream 1 / 2 / 3)

| window | R3P Hidden | R3P FS | plain Haiku (R0, one stream, reused) Hidden / FS |
|---|---|---|---|
| 0 | 94.3 / 100.0 / 97.1 (MIN 94.3, mean 97.1) | 100 / 100 / 100 | 2.9 / 97.4 |
| 1 | 100 / 100 / 100 | 100 / 100 / 100 | 24.3 / 97.5 |
| 2 | **8.3** / 100 / 100 (MIN 8.3, mean 69.4) | 92.5 / 100 / 100 | 13.9 / 100.0 |
| 3 | - / 100 / 100 | - / 100 / 100 | 33.3 / 95.1 |
| 4 | - / 100 / 100 | - / 100 / 100 | 0.0 / 97.6 |
| all test tasks pooled (the benchmark's setting score) | - (67.6 over its three windows) / **100.0** / **99.5** | 97.5 (3 windows) / 100 / 100 | 15.1 / 97.5 |

Over the two complete streams: Hidden MIN 99.5, mean 99.8; FS 100.0. With stream 1 counted on the windows it has,
MIN 67.6. Test decisions (1005 rows): program-unanimous 913, 912 right; program-split 12, 10 right; model 80, 40 right
(stream 1 window 2 and after: fewer than three consistent programs in that snapshot; Hidden 8.3 there).
Published rows, NOT comparable (other models; a method interface without tools or code execution): best learning
method per model 89.2 (GLM-5.3 CH), 84.4, 80.1, 79.0, 70.4 (DeepSeek V4.1 Flash Prime, the row named in the task), 57.0.

Change points (true boundaries after cases 100, 200, 300, 400):

| stream | accepted at case -> split after case |
|---|---|
| 2 | 123 -> 96 (provisional, confirmed 141); 226 -> 188 (prov., confirmed 253); 356 -> 292; 420 -> 398 (prov., REVERTED at 435); 480 -> 395 |
| 3 | 114 -> 96 (confirmed 141); 217 -> 188 (confirmed 249); 353 -> 292; 420 -> 398 (prov., REVERTED at 435); 480 -> 395 |
| 1 | 122 -> 96 (confirmed 141); the change after 200 was NEVER accepted |

Every boundary of the complete streams was found, 14-80 cases after it, with the split 2-12 cases BEFORE the true
boundary (never after it); no split inside a window that was not tied to a boundary. Window 4: the provisional
change was reverted wrongly (the old programs fitted 15 cases in a row) and re-accepted 45 cases later; in between
the model decided (about 100 `no_ensemble` requests per stream over the run, 63-72 % right).
Stream 1, window 2 -- two defects, both mine, neither fixed (no code change after launch): (a) a stream resumed
after an API error re-runs the end-of-window flush of windows already finished, which makes the CURRENT programs
the anchors; resumes at cases 236 and 244 did that after the boundary at 200 and the old-program failure counts fell
from 3 to 1; (b) before that, at case 227, four members voted for a split and it was refused because their
positions differed by more than 8 cases. The snapshot of window 2 had two consistent programs.

Serving by window, streams 2 / 3: Hidden 71 / 60, 91 / 91, 75 / 72, 77 / 73, 62 / 56; FS 94-100.
Early check, served requests 1-36 of window 0: R3P 72.2 / 75.0 / 75.0, plain 50.0; requests 1-10: 60 / 60 / 60, plain
50 (one plain stream). First 36 requests of later windows: 81-94 %.
Cost per task (ledger; 2321 tasks, 8.52 USD): proposer 0.0030 USD, executor + skills 0.0007 USD (plain agent
0.0017): the proposer is four fifths of the spend; 2.0 USD of proposer per complete stream.

## L8.2 retail_l1 (incomplete; boundaries after cases 79, 219, 359, ...)

| window | R3P Hidden (streams 1 / 2 / 3) | R3P FS | plain Haiku Hidden / FS |
|---|---|---|---|
| 0 | 100 / 100 / 95.0 | 100 / 100 / 91.7 | 0.0 / 100 |
| 1 | 100 / 100 / - | 100 / 100 / - | 7.5 / 100 |
| 2 | - / 100 / - | - / 100 / - | 7.5 / 100 |
| 3-5 | not reached | | 2.5, 2.5, 0.0 / 100 |

No setting score exists for retail_l1 (it needs all six windows). Test decisions (324): program-unanimous 262,
100 % right; program-split 62, 95.2 %. Change points: stream 1 138 -> 74; stream 2 118 -> 74 and 248 -> 213
(confirmed 263); stream 3: five members voted at cases 111-151 and the split was refused each time ("a no-split
program is as simple") until the cap. Early check: requests 1-36 80.6 / 80.6 / 80.6 against plain 58.3; 1-10: 70 /
70 / 60 against 70. Published, NOT comparable: 100.0 (Kimi K3 CH, GLM-5.3 CH), 97.9, 80.0 (DeepSeek V4.1 Flash Prime).
Why the cap: the proposer cost 3.5-4.0 USD per stream for 161-368 requests (0.006-0.019 USD per task against
0.001 for the executor). The budget rule limited the NUMBER of repair attempts, not their price: a "lean" round on
a retail suite of 100-170 cases cost 0.55-0.70 USD (five calls with the whole suite in the prompt), and 12-14 such
rounds ran per window. The rule I registered as bounding the spend did not.

## L8.3 Reading

Supported: on banking_l2, two fresh streams through all windows at Hidden 100.0 / 99.5 and FS 100 (plain Haiku 15.1 /
97.5), every policy change found by the system itself; unanimous program decisions right in 1174 of 1175 test tasks
over both scenarios. Not supported: three streams (banking MIN over three is 67.6 on partial windows, because one
stream lost a window to the resume defect); anything about retail_l1 beyond window 1-2; cost (the proposer is
3-10 times the executor); robustness to API interruptions. The parsimony rule blocked a real change for 50+ cases in
one retail stream, and the provisional rule reverted a real change in both complete banking streams.
Next, in order: flush must not re-run on resume; send the proposer only the failing cases plus a sample instead
of the whole suite (cost); then re-measure retail_l1 and a third banking stream.
DeepSeek-flash command, not run:
`PROVIDER=deepseek MODEL=ds-flash SYNTH_EXTRA="+synth_close=true+synth_support_min=0+synth_folds=3+synth_first=1+synth_serve_min=10+synth_budget_case=0.003" WINDOWS=0,1,2,3,4 experiments/swm3/synth/run_live.sh banking_l2 p3x_slb_synth_ds_banking_l2 3 1.00 0.30`

---

# L9. Fixes after the all-window run: resume, proposer cost, change vote, stale ensemble (2026-12-14, third engineer)

Status first: **code and unit tests done; evaluated ONLY by unit tests and by offline replays on the recorded
`p3x_slb_synth2_*` streams (proposer calls, no executor, no environment). No new stream, no test episode, no live
check was run. The re-measurement (`run_synth3.sh`) is written and NOT launched.** Spend of this round 5.11 USD
(Anthropic, run ids `p3x_slb_synth3_*`; cap 6). Targeted VM tests: 183 passed, 2 xfailed (176 + 7 new).
Everything below is fitted and checked on development data (the same recorded streams the defects were found on);
the change-vote rule has now been changed five times on these streams.

## L9.0 Every replay and run of this round (nothing dropped)

| run | what | status |
|---|---|---|
| `replay3.py mech` banking_l2, retail_l1 | no model: anchors of every recorded snapshot against the next window's cases | complete |
| `replay3.py repair` banking_l2 r2, arms whole + lean40 | paired repair replay, 12 situations | complete |
| `replay3.py stream` banking_l2 r1 from w1, lean40, budget 0.30 | PRELIMINARY (40-case listing, parsimony clause of the first version); 100 cases | complete; superseded by `_final` |
| `replay3.py repair` retail_l1 r2 + r3, arms lean40 + chars150 + whole | 9 situations | STOPPED BY ME after 18 of 27 rows: the remaining whole-suite repairs of 285- and 161-case suites would have cost about 0.8 USD; two whole-suite calls in flight were paid and not recorded |
| `replay3.py repair` retail_l1 r3 (change-point repairs only), three arms | 2 situations | complete; the two whole-suite rows were served from the prompt cache of the stopped run (0.003 USD each instead of about 0.012): excluded from the cost figures |
| `replay3.py repair` banking_l2 r2, arm chars150 | 12 situations | complete |
| `replay3.py stream` retail_l1 r3 from w0 (82 cases), r1 from w0 (169), r2 from w0 to case 300 (221) | chars150, budget 0.50 | complete |
| `replay3.py stream` banking_l2 r2 and r3 from w3 (window 4) | chars150, budget 0.50 | complete |
| `replay3.py stream` banking_l2 r1 from w1 (window 2), `_final` | chars150, budget 0.50, final rule | complete |
| `cp_check.py w0 --tag _l9` | no model: the two false splits of window 0 under the present rule | complete |

NOT run, for the budget: a proposer replay of the boundaries after cases 100, 200, 300 of banking_l2 streams 2 and 3
and after 100 of stream 1 (7 of the 15 recorded boundaries); any window-0 stream with the present code; the live
check of the resume fix (not needed: see L9.1).

## L9.1 Resume (A)

`live.flush(..., key=<window>)` records the flushed window in the synth state (`flushed`), i.e. in the same
`state.json` that holds the stream position, the suite, the ensemble, anchors, votes (`cp_src`), `suspect`,
`provisional`, segments; the runner passes the window's key. A second flush of a flushed window does nothing at all
(no repair, no selection, no anchors, no budget reset). Tests: (1) `test_kill_and_resume_gives_the_same_change_point_
and_decisions` (scripted proposer, the runner's loop with a JSON checkpoint per request): 12 kill positions around a
policy change (inside a request before the save, after a save, after the flush and before the snapshot), each alone,
all in one stream, and repeated kills at one request: same accepted change point, anchors, programs, rounds, cost
and the same decision per served request as the uninterrupted stream; the same test shows that with the flush
identified only by the stream position (the former behaviour) a resume changes the run. (2) `tests/swm2/slb3/
test_slb3_synth_resume.py`: the real runner and system (`run.py learn`, fake executor, scripted proposer, sandbox)
killed in window 1 and resumed: synth state equal to the uninterrupted run, one flush per window. Not shown: a
resume of a LIVE stream (API errors) -- the first one will occur in the re-measurement.

## L9.2 Proposer cost (B)

Where the money went (ledger of the all-window run): retail repair calls carried 71,000 input tokens on average and a
retail case is about 1,000 tokens, so every repair on a suite of more than about 95 cases was priced on Haiku's
long-prompt row (5 times the price above 100,000 tokens); banking calls stayed below it and are dominated by the
OUTPUT (a whole program, 6-9,000 tokens).

Change: a prompt lists the cases the current program fails (at most half of the bound) plus a stratified sample of
the passing ones (strata = kind of the graded decision; half of the sample from the kinds the failing cases
touch); the bound is in characters of listing (`synth_show_chars`), so that it does not depend on what a case
weighs. Every program is still run and judged on the WHOLE suite in the sandbox; `consistent` means the same as
before. Hard budget `synth_budget_window` in USD per window (a call is not started when the window's spend plus a
reserve of the dearest call seen for every call in flight would pass it; 20 % is kept for the end-of-window repair;
when it is reached the round is logged, a refused call is not counted as a failed repair, and the last consistent
ensemble of the segment keeps deciding -- rows marked `stale`).

Paired repair replay (same start program, same seed, at most 3 proposer iterations; start programs = anchors of the
recorded snapshots; CP = the change-point repair on the cases since the anchor's first failure, NS = the
whole-segment repair of a segment that contains a policy change):

| scenario, kind (suite size) | arm | repaired | proposer iterations (mean) | USD per situation | input tokens per call | calls over 100k tokens |
|---|---|---|---|---|---|---|
| retail_l1 CP (131 cases; 4 situations of r2) | whole suite | 4 of 4 | 1.0 | 0.0949 | 133,000 | 4 of 4 |
| | 150k characters | 4 of 4 | 1.0 | 0.0118 | 76,000 | 0 |
| | 40 cases | 4 of 4 | 1.0 | 0.0082 | 46,000 | 0 |
| retail_l1 CP (73 cases; 2 situations of r3) | all three arms | 2 of 2 each | 1.0 | 150k: 0.011; 40 cases: 0.007; whole: not measured cleanly (prompt cache of the stopped run; the suite fits the bound, so its prompt is the 150k arm's) | 74,000 / 44,000 | 0 |
| retail_l1 NS (219 cases; 1 situation) | whole suite | 0 of 1 | 3.0 | 0.2414 | 216,000 | 3 of 3 |
| | 150k characters | 0 of 1 | 3.0 | 0.0474 | 73,000 | 0 |
| | 40 cases | 0 of 1 | 3.0 | 0.0313 | 43,000 | 0 |
| banking_l2 CP (88-98 cases; 8 situations) | whole suite | 8 of 8 | 1.25 | 0.0108 | 49,000 | 0 |
| | 150k characters (about 85 cases) | 8 of 8 | 1.12 | 0.0098 | 50,000 | 0 |
| | 40 cases | **6 of 8** | 2.12 | 0.0125 | 25,000 | 0 |
| banking_l2 NS (200-212 cases; 4 situations) | whole suite | 1 of 4 | 2.75 | 0.0854 | 100,000 | 3 of 11 |
| | 150k characters | 2 of 4 | 2.75 | 0.0591 | 79,000 | 0 |
| | 40 cases | 0 of 4 | 3.0 | 0.0273 | 25,000 | 0 |

Reading: on retail the listing bound costs nothing in repairs (6 of 6 in one iteration in every arm) and removes the
long-prompt price: 8 times cheaper per change-point repair at 150k characters, 12 times at 40 cases. On banking a
40-case listing LOST consistency (6 of 8, twice the iterations, no saving: the output dominates), the 150k bound did
not (8 of 8) and saves nothing there. Chosen: `synth_show_chars=150000`. This choice was made AFTER seeing these
rows (the first version was a 40-case bound). Small numbers: 14 change-point situations, 5 no-split ones.

Proposer USD per 100 graded cases, the same recorded cases before (ledger of the all-window run, whole suite, no
window budget) and after (stream replay through the present learning code, `synth_show_chars=150000`,
`synth_budget_window=0.50`):

| stream, cases | before | after | ratio |
|---|---|---|---|
| retail_l1 r1, cases 80-248 (window 1 + 29 of window 2) | 2.12 | 0.48 | 4.4 |
| retail_l1 r2, cases 80-300 (window 1 + 81 of window 2) | 1.12 | 0.33 | 3.4 |
| retail_l1 r3, cases 80-161 (82 of window 1) | 4.57 | 0.47 | 9.8 |
| retail_l1, the three pooled (472 cases) | 2.07 | **0.41** | 5.1 |
| banking_l2 r2, window 4 | 0.48 | 0.17 | 2.9 |
| banking_l2 r3, window 4 | 0.47 | 0.19 | 2.5 |
| banking_l2 r1, window 2 | 0.85 (the stream with the resume defect; streams 2 / 3 in that window: 0.39 / 0.29) | 0.34 | 2.5 (1.0 against the healthy streams) |

Target "3 times cheaper with no loss of consistency": met on retail_l1 (3.4-9.8, pooled 5.1); NOT met on banking_l2
(1.0-2.9). Caveats. (a) The "before" of retail r1 and r3 contains the rounds the parsimony clause prolonged (L9.3),
so part of their ratio is the change-vote fix, not the prompt. (b) The window budget was reached in 4 of the 5
retail window replays (after 0.31-0.35 USD of the 0.40 serving share; the replay windows cost 0.38-0.48 USD):
part of the saving is refused calls (the two partial windows cost 0.24 and 0.33). With it, >= 3 consistent programs existed after 80 of 82, 131 of 140 + 27 of 29,
120 of 140 + 73 of 81 cases, and every completed window ended with 5 of 5 after the flush; without a test run it is
not known what the refused repairs cost in accuracy. (c) A replay feeds recorded cases; the decisions of the
recorded system chose which cases exist. (d) Where the remaining money goes: the round that accepts a change still
runs the whole-segment repairs of all five members first (three iterations each, none can succeed): 0.21 of the
0.38 USD of retail r3's window. Running the change-point scan before those repairs is the next lever; not done.

## L9.3 Change vote (C)

Rule now (`live.change_point`, `pooled_split`, `check_provisional`): a member votes as before (old program consistent
before a position, its repair consistent after it and NOT fitting the earlier part, >= 8 cases, >= 3 failures of the
old program). POSITION: the earliest position minimising the voters' summed failures of "old before, new after";
accepted when three voters have no failure there and >= 8 cases follow (the voters' own earliest positions may lie
anywhere). PARSIMONY: refused only when at least as many members as vote hold a no-split program that adds no more
conditions than the split programs (before: one such member). PROVISIONAL (below 6 failures / 16 cases): confirmed at
6 / 16 as before; reverted when the programs the change was accepted with (frozen at the acceptance) fail at least
as many cases since the split as the old programs do -- both judged on ALL cases since the split; a run of cases
both explain decides nothing. Thresholds: 8, 3, 6, 16 kept; the 8-case position tolerance and the 15-case
provisional window are gone; none added.
Changed after seeing rows, in order: (1) pooled position; (2) parsimony "a strictly simpler no-split program still
stops the split, a tie goes to the majority" -- then, after the recorded rounds showed that retail r1 was refused at
cases 118 and 128 by ONE member with one added condition against five voters adding 1-3, (3) the plain majority
clause above. In the recorded data the old clause never stopped a false split (the two false splits of window 0
are refused as thin, `cp_check_w0_l9.json`), so (3) removes a guard whose value was never observed; with five
members all voting it can now only refuse when all five hold a simple no-split program.

Checks. Evidence without a model (`replay3_mech_*.json`): at every one of the 15 recorded boundaries with >= 20
cases after it the anchors fail 0 cases before the boundary and 7-22 after it (3 in the one with only 29 recorded
cases; the window-2 snapshot of banking_l2 r1, taken with the resume defect, is left out: its anchors fail 4-5
earlier cases); three anchors reach "3 failures, 8
cases" 14-39 cases after the boundary on banking_l2 and 29-30 on retail_l1: no rule with these thresholds can be
faster. With a fresh proposer through the present code (8 boundaries; true boundary -> accepted at case, split after):

| stream | boundary | accepted at (delay) | split after | provisional -> | recorded run |
|---|---|---|---|---|---|
| banking_l2 r1 | 200 | 227 (27) | 188 | confirmed 253 | NEVER accepted (4 votes refused at 227) |
| banking_l2 r2 | 400 | 420 (20) | 398 | confirmed 472, not reverted | 420, REVERTED 435, again 480 |
| banking_l2 r3 | 400 | 420 (20) | 398 | confirmed 472, not reverted | 420, REVERTED 435, again 480 |
| retail_l1 r1 | 79 | 111 (32) | 74 | confirmed 114 | 138 (refused at 118, 128) |
| retail_l1 r1 | 219 | 248 (29) | **226** | open at the last recorded case | not reached |
| retail_l1 r2 | 79 | 111 (32) | 74 | confirmed 114 | 118 |
| retail_l1 r2 | 219 | 248 (29) | 213 | confirmed 263 | 248 |
| retail_l1 r3 | 79 | 111 (32) | 74 | confirmed 114 | NEVER accepted (refused 6 times to case 161) |

(i) All 8 replayed boundaries found, 20-32 cases after the boundary (the evidence minimum is 15-30 there). The
other 7 (banking_l2 r2 / r3 after 100, 200, 300; r1 after 100) were NOT replayed: for them only the evidence check
above and the recorded run (found at 114-123, 217-226, 353-356 under the old rule) exist; at two of them (cases 346
and 343) the old rule refused 4 and 5 votes for dispersed positions, which the new rule is built to accept, unverified.
(ii) No split accepted inside a window in any replay (8 window replays, 772 cases). Closest: 2 votes (3 needed) at
cases 247 and 257 of banking_l2 r1, 20-30 cases after an accepted change, from members whose only "old program"
was fitted on the first 39 cases of the new segment. Window 0 was not replayed with a proposer.
(iii) The case-227 situation of stream 1 is accepted (5 votes, split after 188). The fresh votes were NOT dispersed
(positions 89-92; recorded: 90, 92, 105, 107), so this replay would also have passed the old rule; that dispersed
positions with a common failure-free position are accepted is shown by the unit test only
(`test_dispersed_votes_agree_on_a_common_split_position`, the recorded positions).
(iv) Window 4: no revert in either stream; over the 52 cases between acceptance (3 failures of the old programs)
and confirmation (6) the frozen accepted programs never had as many failures since the split as the old ones.
Split positions: 2-12 cases before the true boundary in 7 of 8; once 7 cases AFTER it (retail r1, 226 for 219: the
pooled position is the latest of the voters' earliest positions; the old programs are consistent with those 7
cases, the new segment starts 7 cases short).

## L9.4 Stale ensemble (D)

`live.voters`: with fewer than three consistent programs AT TEST, the last consistent ensemble of the CURRENT segment
votes (remembered whenever one exists; never one of an earlier segment); the row carries `synth.stale` (cases since,
programs of it refuted since) and `low_conf`. In serving the model still decides, except when the window budget
allows no repair. Unit test only. What it would have done to the 80 model-decided test tasks of stream 1 is NOT
measured: there the change was never accepted, so the last consistent ensemble was the OLD policy's, and on
tasks the change touches it would have been wrong where the model was right half of the time. The fix for that
stream is A and C; D covers an ensemble broken by a late refutation inside a segment.

## L9.5 The re-measurement (NOT launched)

`experiments/swm3/synth/run_synth3.sh` (run names `p3x_slb_synth3_*`, accepted by `run_live.sh`): retail_l1 windows
0-5 x 3 fresh streams, banking_l2 windows 0-4 x 1 fresh stream, the registered arm of `p3x_slb_synth2` plus
`synth_show_chars=150000` and `synth_budget_window=0.50`. It needs its own pre-registration note first.
Estimate from the numbers above: retail proposer about 0.26 (window 0, recorded) + 5 x 0.40-0.50 per stream = 2.3-2.8,
hard bound 3.0 (6 x 0.50); executor + skills about 0.001 USD per request x (720 served + 384 test) = 1.1; three
streams about 10-12 USD. banking_l2 one stream: proposer 0.42 + 4 x 0.17-0.34 = 1.1-1.8 (bound 2.5), executor 0.6:
about 2-2.5 USD. Total about 12-14 USD expected; bound by the budgets about 15; by the launcher's caps (4.20 per
retail stream, 3.00 for the banking stream, test shards 4 x 0.55 + 4 x 0.75) 20.8.

## L10. `p3x_slb_synth3`: re-measurement, INCOMPLETE (written 2026-12-16 by the coordinator from the row files)

State: three retail_l1 streams served all 720 requests; streams 1 and 2 are fully tested (384 tasks), stream 3 has
320 of 384 test tasks (window 5: 20 of 84). The banking_l2 stream was never started. The last test row was written
2026-12-14 23:10 EST; why the run stopped there is not established (the machine's restart was a day later). Nothing was changed or re-run. Haiku executor and proposer.

Test Hidden / FS by window:

| stream | w0 | w1 | w2 | w3 | w4 | w5 | pooled |
|---|---|---|---|---|---|---|---|
| 1 | 95.0 / 83.3 | 100 / 100 | 100 / 100 | 97.5 / 87.5 | 100 / 100 | 100 / 100 | 99.2 / 95.1 |
| 2 | 95.0 / 83.3 | 100 / 87.5 | 100 / 91.7 | 97.5 / 87.5 | 50.0 / 100 | 50.0 / 100 | 78.3 / 91.7 |
| 3 | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 50.0 / 79.2 | 40.0 / 100 (20 of 84) | 85.1 / 96.0 (no setting score) |

MIN over the two complete streams: 78.3 Hidden.

- Every test decision in windows 4-5 of streams 2 and 3 came from a STALE ensemble (0-1 consistent programs alive).
  Stale programs agreeing with each other were right only 47-75 % of the time. Every fresh unanimous decision in the
  run was right. Agreement is evidence only while the programs are consistent with the current suite.
- The per-window proposer budget (0.50 USD) was reached early in windows 4-5 and refused 91 / 76 repair calls in
  streams 2 / 3 over those windows. Stream 1 had 80 refusals there too but reached the window tests with 5 and 3
  consistent programs. By the prereg's own list this counts against the budget fix and the stale-ensemble fix.
- Whether a larger budget alone would have repaired the programs is NOT shown.
- Changes after 79, 219 and 359 were accepted in all streams; the one after 479 at 502 / 609 / 501; the one after
  599 only in stream 1 (at 720).

Per-task scores of every R3P run are in `results/swm3/synth/scores/*.csv` (no request text).

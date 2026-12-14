# Continual-ARC shake-down: results (2026-12-13)

Pre-registration: `PREREG.md`. Benchmark `unifyai/continual-arc@1abf1eb`, unmodified, in the Colima VM. Model: `ds-flash`
for every call. One seed (0), `arc2-smoke`, first 30 stream rounds (4 tasks, met 6 / 6 / 15 / 2 times). A shake-down
of the adapter: one run per cell, no intervals. Count-only summaries: `<run>/summary.json`.

## Table (budget used = 100 x mean charge / 16, lower is better)
| run | n | budget used | solved | examples / inst | wrong / inst | model calls | USD |
|---|---|---|---|---|---|---|---|
| stream, ours (stateful) | 30 | 29.0% | 73% | 0.63 | 1.07 | 66 + 3 learning | 0.220 |
| stream, same learner reset each | 30 | 43.3% | 67% | 2.53 | 1.40 | 135 | 0.320 |
| seen test, ours frozen (CUT at its cap) | 7 of 16 ended | 0% on those 7 | 7/7 | 0 | 0 | 20 (on the open ones) | 0.105 |
| held-out test, ours frozen | 8 | 89.1% | 1/8 | 2.62 | 3.50 | 43 | 0.151 |
| held-out test, reset | 8 | 89.1% | 1/8 | 2.62 | 2.88 | 44 | 0.159 |

Stream by exposure index, same instances (ours | reset): first (n=4) 39.1% / 75% solved | 59.4% / 50%; 2nd-3rd (7)
42.9% / 57% | 40.2% / 71%; 4th-6th (9) 34.7% / 67% | 52.8% / 56%; 7th+ (10) 10.0% / 90% | 30.6% / 80%.
Exposures 2+ pooled (26): ours 27.4%, reset 40.9%.

Skills: 2 stored (of 4 tasks), 3 program versions, 19 re-applications, 18 correct at zero charge and no model call,
1 wrong (marked stale, one example bought, repaired in the same instance at charge 2). 0 recognitions by behaviour
under another name. Knowledge: 3 consolidation calls, 3 helpers admitted (0 rejected), 2 concepts, 415 tokens.
Total spend of this work (ledger, run ids `p3x_carc_*`): 1.016 USD of the 1.50 cap, development included.

## Reading, by the pre-registered rules
- Recurring tasks get cheaper: supported descriptively (ours 27.4% on exposures 2+, below its own first exposures,
  39.1%, and below the reset on the same instances, 40.9%). The whole gain comes from the two tasks with a stored
  program (21 of 30 instances). On the other two tasks ours was no better than the reset, and on one of them worse:
  it solved the first exposure only through a fallback answer (a program that did not reproduce every example, so
  nothing was stored) and then failed all 5 returns, where the reset solved 1 of them.
- Capability: the reset solved 2 of 4 first exposures and 67% of the stream, above the bar set beforehand. But
  3 of the 4 tasks were only ever solved through examples-fitting without reasoning; of the reasoning calls (28,000
  token limit), most were cut off before any answer (ours stream 8 of 12, held-out 7 of 7), i.e. paid for nothing.
- Held-out (8 tasks): 1 of 8 for both; no difference, floor reading. The knowledge store had 2 concepts and 3
  helpers from 2 tasks; this run says nothing about the generalisation bet.

## Deviations from PREREG
- Seen test cut by its 0.10 cap: instances of one round are served in turn, so the 7 that ended are the cheap ones
  (all re-applications of the 2 stored skills, 7 of 7 correct; the 8th such instance and the 8 instances of the two
  tasks without a skill were still open). Not a seen-test score.
- Held-out caps raised from 0.15 to 0.24 before those runs started, so that a cut could not bias them the same
  way; neither reached 0.16.
- PREREG first said "5 tasks"; the cut stream has 4 (corrected in the file before any run).
- Not run: the repository's `BareProgramLibraryLearner` on ds-flash (needs the baselines' proxy / sandbox stack and
  a second set of derivations).

## Published reference numbers (`runs/arc2/*/summary.json` at the same commit; Kimi K3.1 Pro, medium effort, seed 0)
| method | stream (200) | seen test (100) | held-out test (100) |
|---|---|---|---|
| stateless floor (KC0) | 62.5% used, 61% solved | 55.8%, 66% | 88.2%, 17% |
| demo cache (KC) | 43.4%, 71% | 32.4%, 74% | 86.8%, 20% |
| program library (KP) | 14.3%, 91% | 2.8%, 99% | 76.8%, 30% |
| program library wiped (KP0) | 49.7%, 70.5% | 41.4%, 81% | 79.6%, 28% |
| expert-guided harness (KE) / wiped (KE0) | 19.2%, 87.5% / 43.8%, 79.5% | 15.2%, 86% / 43.1%, 77% | 83.7%, 22% / 80.1%, 26% |

No Opus run on the arc2 track is published. The paper gives only a first-sight rate (three examples, one answer):
Claude Opus 5.5 at max effort 91% on the public arc2 tasks; Kimi K3.1 Pro 32%, GLM-5.3 Flash 12%.

## Hygiene
No canary string or do-not-train notice was found in the repository files read (README, docs, data and runs READMEs,
licences, source); the instances are published in git and on Hugging Face (code Apache-2.0, run records CC BY 4.0).
Task content, programs, examples, schedules and traces of our runs stay on the VM disk; nothing of them is here.

---

# Round 2 (2026-12-14): suite + counterexample-guided derivation + ensemble, proposer `claude-haiku-5-5`

Pre-registration: `PREREG.md`, "Round 2" with its amendment and the post-hoc variant note. Learner:
`src/swm2/carc/ensemble.py` (driver `experiments/swm3/carc/run.py --learner ens`, script `ens.sh`). Same benchmark
commit, same slice as the shake-down (`arc2-smoke` seed 0, first 30 stream rounds; 4 tasks met 6 / 7 / 15 / 2 times),
so **the slice had been seen before** (shake-down rows; no task content in code or prompts). One run per cell, no
intervals. K=5 programs per task, 3 consistent programs must agree, 20 model calls per instance, 16,000 tokens per
call, default effort. Count-only summaries: `<run>/summary.json`.

## Table (budget used = 100 x mean charge / 16, lower is better)
| run | n | budget used | solved | examples / inst | wrong / inst | model calls / inst | USD |
|---|---|---|---|---|---|---|---|
| stream, stateful `e30_ours` | 30 | **17.1%** | 90% | 0.97 | 1.13 | 5.7 (+3 library, +41 post-hoc in total) | 0.787 |
| stream, same learner reset each `e30_reset` | 30 | 30.4% | 90% | 3.03 | 1.37 | 11.3 | 0.881 |
| seen test, frozen `e30_seen_ours` | 16 | **5.5%** | 100% | 0.44 | 0.44 | 5.0 | 0.326 |
| seen test, reset `e30_seen_reset` | 16 | 34.4% | 81% | 2.81 | 1.81 | 14.1 | 0.599 |
| held-out, frozen with library `e30_ho_ours` | 8 | 78.1% | 2/8 | 2.50 | 4.88 | 17.9 | 0.310 |
| held-out, reset `e30_ho_reset` | 8 | 80.5% | 2/8 | 2.62 | 5.12 | 18.0 | 0.336 |
| post-hoc variant: stream, stateful, majority rule `e31_ours` | 30 | 21.7% | 83% | 0.80 | 1.57 | 6.6 | 0.738 |

No run was cut by a cap (the per-instance cap is the 20 calls; the seen test ran whole this time). Shake-down, same
slice, DeepSeek flash, one program per task: 29.0% / 73% stateful, 43.3% / 67% reset.

Stream by exposure index (stateful | reset, same instances): first (n=4) 37.5% / 3 of 4 solved | 31.2% / 4 of 4;
2nd-3rd (7) 19.6% / 86% | 28.6% / 86%; 4th-6th (9) 19.4% / 89% | 45.8% / 78%; 7th+ (10) 5.0% / 100% | 17.5% / 100%.
Exposures 2+ pooled (26): stateful 13.9%, reset 30.3%. 14 of 30 instances were answered by the stored ensemble at
zero charge and zero model calls (seen test: 11 of 16).

By task (stateful | reset, budget used / solved): task A (6 instances) 6.2% / 6 | 26.0% / 6; task B (7) 54.5% / 4 |
64.3% / 4; task C (15) 5.0% / 15 | 17.5% / 15; task D (2) 9.4% / 2 | 21.9% / 2.

## What the parts did
- **Derivation.** A consistent program was found for 3 of the 4 tasks (the shake-down: 2 of 4). Cut replies: 10 of 216
  calls (stateful), 4 of 340 (reset); every one was followed by a forced continuation that returned a program (14 of
  14) -- the "token limit, no output" loss is gone. Instances that needed derivation took 14.3 calls on average
  (stateful; includes the unsolved task at 20 every time), 11.3 (reset).
- **The task without a program (B).** No consistent program in any of its 7 visits in any run, nor in 4 post-hoc
  derivations against a suite that grew to 12 pairs (41 calls). It was still solved 4 of 7 times (stateful and reset
  alike) by fallback answers of partial programs. Nothing was stored for it (marked unsolved each time, as designed),
  so it cost 20 calls on every return and 61 of the stateful run's 82 budget units. Whether it is solved on a given
  visit is close to chance: the variant run solved it 2 of 7 times (87 units), which is the whole difference between
  the two stateful runs.
- **Agreement vs correctness** (all seven runs pooled, every submission): at least 3 consistent programs unanimous
  74 of 84 right (88%); a single consistent program 12 of 24; plurality without majority rule 7 of 18; fallback
  (no consistent program) 15 of 219. Unanimity of a STORED ensemble on a known task, submitted with no purchase
  and no model call: 25 of 25 right in `e30_ours` + `e30_seen_ours`. Unanimity on a first sight with 2 examples is the weak case (reset: 11 of 16 first
  submissions right): five programs can share one wrong reading of two examples. This is well below the ~99.8% seen
  on the other benchmark, where suites held dozens of cases.
- **Splits.** In `e30_ours` stored members split in 5 instances and 13 examples were bought for it (once 5 in one
  instance, the split never closing); the answer finally submitted was right in all 5. Variant `e31_ours` (code
  changed after reading those rows: submit when more than half of at least 3 live members agree): 5 majority
  submissions, 4 right; on the three tasks with an ensemble it used 17 units against 21. Its total is worse (21.7%
  vs 17.1%) only through task B above. One run each: the split rule's effect is small next to that noise and is not
  established.
- **Recurrence repair.** A wrong answer from a stored ensemble did not occur in `e30_ours`; it occurred once in
  `e31_ours` (a majority submission): one example was bought, the members repaired, the instance solved (charge 2).
- **Helper library (held-out).** 6 helpers and 3 concepts were admitted (each helper verified by a rewritten program
  that still passes its suite). Held-out with the library vs without: 2 of 8 solved both, 78.1% vs 80.5% budget used
  (a difference of 6 units, all on one instance both arms solved), 17.9 vs 18.0 derivation calls per task. **No
  measurable help**; 6 of 8 held-out tasks never got a consistent program in either arm. The limit on held-out is
  the proposer's ability to derive, which a library from 3 tasks does not change.

## Reading by the pre-registered rules
- Stateful clearly ahead of reset: yes (exposures 2+: 13.9% vs 30.3%, 16 points; the variant run 18.8%).
- Solves most first exposures: 3 of 4 (the threshold exactly); the reset solved 4 of 4, its fourth by a fallback answer.
- Both hold, so a cost estimate for the full run follows; nothing was launched.

## Cost estimate for full `arc2` seed 0 (not launched)
From the per-instance spend above (Haiku 5.5, about 0.0035 USD per call):
| part | instances | USD per instance here | estimate | wall time, one process |
|---|---|---|---|---|
| stream, stateful | 200 | 0.026 | 5.2 | ~3.5 h |
| stream, reset | 200 | 0.029 | 5.9 | ~4.6 h |
| seen, stateful / reset | 100 / 100 | 0.020 / 0.037 | 2.0 / 3.7 | ~1.4 h / ~2.7 h |
| held-out, stateful / reset | 100 / 100 | 0.039 / 0.042 | 3.9 / 4.2 | ~2.5 h / ~3 h |
Central total about **25 USD** (stateful arm alone about 11). It scales with the share of tasks that never get a
program (about 0.07 USD per visit at the 20-call cap): if half the stream tasks were like task B the total would be
about 40-45 USD. About 18 h serial, 9-10 h with two processes. The round's budget (10 USD, 4.29 spent) does not hold
it. A full `arc2` seed-0 run also opens the non-smoke task block of seed 0, which is sealed now.

## Published reference and where the smoke numbers sit
Full `arc2`, seed 0, Kimi K3.1 Pro (table of the shake-down section above): program library (KP) stream 14.3% used /
91% solved, seen 2.8% / 99%, held-out 76.8% / 30%; stateless floor (KC0) 62.5% / 61%. **No smoke run is published**
(0 files under `runs/` for a smoke configuration), so there is no same-slice comparison, and full-run numbers are not
comparable with smoke numbers. The nearest the records allow: the 4 tasks of our slice are in the published arc2
stream, where they recur at most 8 times; restricting both sides to the same task and exposure index (23 instances;
different instances, stream order and model):
| | budget used | solved |
|---|---|---|
| ours stateful (Haiku 5.5) | 20.9% | 87% |
| ours reset | 34.2% | 87% |
| KP program library (Kimi K3.1 Pro) | 14.1% | 91% |
| KP0 library wiped | 38.9% | 74% |
| KC demo cache / KC0 stateless | 30.2% / 45.7% | 91% / 83% |
On these 4 tasks the published library method is ahead of ours (its gap is on task B: 37.5% vs 54.5%; on the other
three tasks 3.9% vs 6.2% over 16 matched instances). Our smoke held-out (2 of 8) and seen (5.5%) numbers are on 8
and 16 instances and say only "same region as published", not more.

## Runs of this round (all)
Completed: `dev_e3` (probe, 3 instances, K=3, 8,000 tokens by mistake; 0.07 USD), `dev_e3b` (probe, 3 instances, K=5
with effort escalation; 0.24), `e30_ours`, `e30_reset`, `e30_seen_ours`, `e30_seen_reset`, `e30_ho_ours`,
`e30_ho_reset`, `e31_ours` (post-hoc variant). Abandoned: one start of `dev_e3b` killed by the memory watchdog before
any model call (ledger read in five threads; fixed). Fake-model plumbing runs: no cost. Not run: the variant's seen /
held-out tests, the DeepSeek-flash command (`CARC_MODEL=ds-flash CARC_TAG=d30 experiments/swm3/carc/ens.sh`, ready,
untested live: no DeepSeek spend allowed), the repository's own program-library baseline on Haiku.
Code changes after seeing rows: (1) after the probes, before the `e30` runs: K 3 -> 5, agree 2 -> 3, 12 -> 20 calls,
escalation added then switched off (PREREG amendment); (2) after the `e30` rows: the optional majority split rule
(default unchanged; `e30_seen_reset` and `e30_ho_reset` started after that edit with the default rule, behaviour
identical). Spend of the round: 4.29 USD Anthropic (ledger run ids `p3x_carc_dev_e3*`, `p3x_carc_e30_*`,
`p3x_carc_e31_ours`), 0 DeepSeek. No refusals, no provider errors.

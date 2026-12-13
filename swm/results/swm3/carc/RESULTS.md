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

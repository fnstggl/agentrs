# A learned ranker chose worse programs

[Locked plan](https://github.com/fnstggl/agentrs/blob/24b065ebef9c713e566895dfe9e5123932d2afc5/evidence/survival_plan.md) · [Method](survival.cjs) · [Audit](survival_audit.json) · [Records 1](survival_0.jsonl) · [2](survival_1.jsonl) · [3](survival_2.jsonl)

On 96 paired synthetic recipients in 24 independent operation histories, the protected fixed rule beat the learned rule by .01121 MSE, paired 95% bootstrap interval [.00360,.02033]. Reject promotion. The 12 changed decisions included two sides of an indistinguishable pair that merely exchanged the winning side. The 95% intervals in the audit use histories, not the 96 correlated tasks. Its delta is row loss minus the both-learned loss.

| Deployment | Mean MSE | Nested chain only |
| --- | ---: | ---: |
| Eight rows, before purchases | .11997 | .10301 |
| Original program, readout refitted at twelve | .12406 | .11672 |
| Fresh screen at twelve | .03817 | .05130 |
| Hold initial set of 32 | .03945 | .04671 |
| Protect the previous winner and rescreen | .02315 | .03002 |
| Protect, then rank by leave-one-out error | .02206 | .02719 |
| Learn protection only | .02500 | .03146 |
| Learn ranking only | .02904 | .03246 |
| Learn both | .03436 | .04309 |
| Learn both from all options | .02946 | .03749 |

The analytical alternative's small advantage is exploratory. A program selected by hindsight from the fixed shortlist would have .00397 loss. This measures capacity conditional on the realized choices. It is inaccessible to the learner.

**Mechanism.** The learned score compares candidate diagnostics against the incumbent and best-in-hindsight in practice, via a linear fit to log differences in error. At test time it sees only features of the new task. The score includes a penalty on slope magnitude. A readout with small slope can compensate for the wrong program on limited support. There is no reason a linear combination of marginal diagnostics should distinguish those explanations when the observed columns agree. Replacing just the last ranking accounts for .00590 excess error and just the carry step .00185. They interact.

**Stronger obstruction.** Six recipients received zero offers breaking an equality between two inputs. They contribute 56.39% of total fixed-rule loss. Mean MSE .20882 there versus .01077 on the other 90, a descriptive association. On history 501 pair 1 the initial eight labels, four purchased responses, offers and predictions are identical for both problems. Program 383 incurs .0020 and .8581. Changing to 1755 gives .8340 and .0051. No deterministic ranker can distinguish these two histories. Both twins are always counted. The remedy to test is paying for information that separates otherwise equivalent explanations. The investigator never sees the generator's offer mask.

**Cost and reproduction.** See plan commands. Four paid replies per recipient. Each full search here used 26,000 candidate fits, hold used 15,000. Every deployment adds one fresh readout. Model practice across 16 histories needed 1,664,000 search fits plus 102,400 counterfactual refits, 4,096 component samples, 512 initial and 256 paid labels and 6,144 grading labels. The entire comparison shares prefixes and duplicate beams. Its counts include 76,800 evaluator-only hindsight refits. Practice on history 201 and a check on 202 were extra pilot work. The V8 run took 76.4 s for practice and 92.2 s for evaluation. A separate Node 24.24.0 rerun from scratch took 14.41 s and 18.33 s wall (16.94 and 21.61 user CPU seconds). All 96 purchase paths and all arm choices matched. Maximum loss difference 2.7e-15. No claim of equal wall time or broad domain transfer. This JavaScript experiment uses a different search language and worlds from the PyTorch evaluation.

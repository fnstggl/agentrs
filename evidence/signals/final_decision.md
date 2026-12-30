# Better selection after simulated refitting. No advantage from editing transitions.

[Registration](https://github.com/fnstggl/agentrs/blob/e3352af06132e45da79e5621a4dc4d188d9362c8/evidence/signals/final_plan.md) · [Trial](../lab/signal_final.py) · [Reader](../lab/signal_final_read.py) · [Paired estimates](final.json) · [Structural certificates](capacity.json) · [Identification](bound.json)

Hold G2. Retire this source. Keep the post-refit simulation selector without additional edits as a comparator. Every arm below sees the same responses. 16 fresh histories, 64 primary jobs, 6,144 fresh longer strings. Accuracy in percent.

| Selector | 16 | 32 | Minimum errors at 32 given perfect state labels |
|---|---:|---:|---:|
| Practice regression |94.51|94.81|274|
| Forecast agreement |95.46|95.91|242|
| Simulation with transition changes |95.31|97.56|143|
| Simulation without transition changes |95.51|97.67|141|
| Restart with simulation |95.31|99.15|50|
| Restart with regression |94.51|99.19| |

The simulated devices come entirely from the fitted two-bit hypothesis set. Search proposes splits or redirects, then validates changes on new draws. The principal comparisons against practice regression pass. Reduction in unavoidable errors 2.13 [0.91,3.61] percentage points. Accuracy benefit at 32 after refitting +2.75 [1.04,4.72]. The next criterion fails. Against the same simulated selector without edits, the benefit is −0.11 [−0.83,0.50]. No further inferential credit. The live graph ties its clean reconstruction at 16 and trails it by 1.60 [0.59,2.78] points at 32. It corrects 150 and breaks 12 after new evidence. In the three-channel stress group 93.85 vs 96.32 restart at 32. The sampled keep and inversion controls reach 100%.

41,268 edits tried on primary cases, 24 of 64 final graphs changed, 16 larger. Reversing the last accepted edit on those 24 loses 20 correct answers in aggregate, yet selecting without any edits earns seven more than the live system. On jobs without an edit the registered cut redirects a frequently used edge. Do not attribute the pooled cut effect to the changes. Every restoration verified. 160 fresh interpreters, 1,318 distinct within-job programs. Aggregate 166.42 parent CPU seconds including 45.06 practice, plus 20.61 child. 32,768 practice labels. No claim of full work parity or cost improvement.

## Is the right graph even available?

Post hoc only. [Audit](../lab/signal_capacity.py) rebuilds the candidate pool, applies each accepted edit in order, checks the result and traverses the reachable product with a reference transition system built from the synthetic host. Contradictory answers at a single frozen state prove impossibility for any terminal labels. An exhausted product without a contradiction proves representability on all finite words, including empty. This is a stronger criterion than accuracy under the test distribution.

* 57/64 initial pools contain an adequate graph. Live chooses an adequate one in 27 and fits 26 exactly. Editing never recovers a job outside the original pool's coverage. At 32 cold achieves 37 exact. Even 100% on the sampled controls does not imply global correctness.
* [Identification check](../lab/signal_bound.py) gives a hypothetical observer the true family and uniform independent channel prior, without a seed. Enumerate 110 × 110 ordered pairs and merge identical full behaviors. Conditional on that prior, the best possible exact-behavior decision averages 66.29% at 16 and 80.68% at 32. These are conditional expectations, not bounds on the realized sample or on terminal accuracy. The true family is given only to this diagnostic.
* At 16, 44/64 transcripts still admit multiple behaviors. Among the 37 inadequate live graphs, 29 were ambiguous and eight already identifiable under that privileged model. By 32 only 16 of the 37 remain ambiguous. The extra evidence resolves ambiguity for 13 inadequate graphs too late for rewiring. A distinguishing question can sometimes be generated before commitment, provided both alternatives survive. The old offer pool need not contain it.

Run python -m lab.signal_final H DIR/H.json from evidence with single-threaded BLAS for H 89801–89816 in a fresh directory. Run python -m lab.signal_final_read DIR, python -m lab.signal_capacity DIR and python -m lab.signal_bound DIR to recheck. No post hoc data enter the trial.

In all 44 ambiguous primary cases at 16 the two highest-mass distinct behaviors can be distinguished by a word of length at most three. In 22 cases that takes just one press. This assumes free choice of a reset string, including short strings outside the registered acquisition pool. It does not establish that the true behavior is one of those two.

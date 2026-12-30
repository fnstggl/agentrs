# Two separable causes of error

This is a post-hoc diagnosis of the locked programs, never a new learner
or a score used to choose a program. See ceiling.py and ceiling.jsonl.

1. For each 16-transaction transcript, condition on every compatible map
   with its exact sampling probability. Give the judge true mode and
   polarity. For each new input, the smaller posterior class mass is a
   lower bound on expected error under the stated generator and these
   particular transcripts. Conditional on past replies the public buyer
   selects the same next experiment for all surviving maps. No assumption
   of uniformly random experiments is needed. The bound permits arbitrary
   predictions. It is not a bound on every eight-question strategy.
2. Independently bucket actual goals by the bit before the locked head.
   Give an oracle every evaluation label for the sole purpose of computing
   the error floor, never to redeploy. The best two-bucket head must miss
   at least the sum of minority counts. Nothing else reaches the readout.

| Condition | Expected 16 error | Conditional minimum | Actual mistakes | Unavoidable with this bit |
|---|---:|---:|---:|---:|
| Shared keys | 10.24% | 8.05% | 166 | 158 |
| Private names | 8.45% | 5.56% | 148 | 148 |

Even an unrestricted head on the frozen feature with the goal labels
could rescue only 8 of 314 mistakes. At 32 the conditional minimum is zero
in all these changed cases. The additional answers settle distinctions
that the frozen program has already discarded. A richer fitter over the
same bit is a poor direction. A new procedure must learn a compact
intermediate representation that preserves unresolved alternatives the
permitted head can use. It must outperform fresh pooled induction under
the existing cap. A task with a perfect 32-label solver cannot establish
that. No beneficiary is selected by these calculations.

    python -m pool_lab.ceiling /tmp/archive.jsonl | diff - pool_lab/ceiling.jsonl

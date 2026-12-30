# What can be guaranteed before freezing a representation?

G2 stays open. Retire this finite source after two passes. This is an exhaustive positive result within a stated prior and a negative comparison with restart. The planner and the compiler are engineered. Neither the state bound nor the action alphabet was discovered. No new rows in the promotion ledger.

## Result

A reset experiment supplies just the last bit after a chosen binary word, including a possible empty word. No intermediate states or rewards. There are exactly 57,068 distinct terminal functions realizable with at most four reachable states. Count a success only for equality on **every finite input**, even arbitrarily far beyond training. This differs from mean goal accuracy on a sample of words.

| Exact functions out of 57,068 | 16 labels | 32 labels |
|---|---:|---:|
| Shortest distinct words, best possible exact count for that schedule | 7,394 | 34,212 |
| First graph basis, fit from zero | 48,139 | 57,068 |
| Centered graph basis, fit from zero | 48,512 | 57,068 |
| Cold enumeration on the same labels, exact count | 48,512 | 57,068 |

The centered version reaches the maximum for **these transcripts** under uniform weighting. A different policy can do better at 16. The ordinary greedy split in explore.log gives 52,020 transcripts but leaves up to 41 alternatives and as many as 40 still-unmeasured linear directions (late.log). Neither schedule is a trained blind policy. No less-compute claim. The cold count follows from counting response classes, without a timed cold race. For each class, fresh enumeration and taking any one consistent minimal machine is exactly right on one member. No deterministic predictor given only those observations can exceed one. At 32 each member has distinct responses. An independent implementation could train on the very same observations and match the result. No positive margin is possible here.

[First exhaustive run](audit.log) · [Centered run](refit.log) · [First revision](https://github.com/fnstggl/agentrs/commit/3d9ebbbd770030b62d15919d769dc80ff447ff0d) · [Tests](final_tests.log)

## How it works

1. Enumerate accessible rooted transition graphs in first-visit order, assign bits and discard nonminimal graphs by partition refinement. This names each minimal device once. Counts by size are 2, 24, 1,028 and 56,014. Check every pair has distinct signatures through length six by counting unique rows. Six suffices because two devices together have at most eight states, starting from two output classes, and every strict refinement adds a class.
2. [Choose tests](../lab/span_policy.py) that protect explanations which rarely disagree. Rank a split using the smaller weighted side, downweight long strings, and weight each behavior inversely by a power of one plus its count of minority responses. The first three observations determine which setting to use. These settings were chosen with access to the entire prior. The planner has no access to the current hidden ID. Exhaustive traversal reuses shared prefixes. The [online caller](../lab/span_live.py) can run on just a function returning one bit.
3. At 16, use reachable one-hot state vectors of the remaining devices, concatenated, and close their binary linear span under both commands. Transitions and output projection are linear on this encoding. Once a vector is dependent, all its continuations are combinations of continuations of earlier vectors. Select [independent terminal rows](../lab/span.py) with an already paid positive row first if present. At most 17 alternatives remain and at most 16 extra measurements suffice. Only 68 devices need all 16 additional independent labels. Padding uses distinct words, all charged.
4. The frozen graph maps any input to the coordinates of its terminal row in this basis. A row is the vector of possible answers across the remaining machines. Compute it implicitly by XOR of state features of reachable joins of at most three components each. [Refitting](../lab/span_vm.py) receives only immutable graph bytes and word/bit pairs. It solves linear equations modulo two. It cannot replace a component or replan. With a complete basis, the learned linear functional returns the true answer on every word. This is a factorization of a supplied finite hypothesis space. It can express selection of one of its members. Calling it open-ended invention would overstate the result.
5. The first convention set unmeasured coefficients to zero. This sometimes produced a behavior outside the consistent set despite perfect fit. [Centering](../lab/span_center.py) adds the common all-one response row to each independent row positive in the first surviving column, except the common row itself. The transform is its own inverse. Before additional evidence, setting free weights to zero now predicts that survivor exactly. On an all-zero prefix the zero function is consistent. This restores 373 exact answers with identical questions and identical transitions.
6. [Verify](../lab/span_verify.py) the emitted instruction sequence, decode its actual transitions and output tables, then check the parity difference against the target on a spanning set of reachable joint states. This second elimination uses different state spaces and pivot order. Removing one non-loop transition by redirecting it to its source with the head unchanged broke equivalence on 55,536 devices. Each mismatch had an explicit witness checked in the VM. All 57,068 restorations recovered the original bytes. This says transitions matter, without showing an advantage over cold inference.

Each run also executed 57,068 final serialized programs in batches in clean interpreters on five sentinel inputs. The proof of equivalence handles the infinitely many other words. The sentinel appended to read the pre-update output is a VM convention and never a purchased answer. Largest feature encoding 1,766 JSON bytes, at most six delayed registers. Across the panel each revision charges 1,826,176 terminal labels and 6,264,626 input symbols. Longest measured word 10. Timing logs include verification and share computation across devices. They exclude design search. This is a fixed-budget diagnostic without learned stopping, retention across recipients or a matched work advantage.

## Explicit counterexample

[Boundary run](boundary.log). The always-zero controller and a five-state controller detecting a suffix of four zeros give identical answers to all 32 adaptively purchased words. The latter tracks a trailing run saturated at four. On 0000 the exported graph is wrong. No change to the fitter can fix both under that transcript. This is a failure of the prior and acquisition policy, not an impossibility theorem about 32 purchases. Test for missing mechanisms before extrapolating.

Run from evidence with OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1. The design probes used PYTHONPATH=. python certainty/NAME.py, including failed breadth limits and the float-rank pilot. Their logs are retained. The two main checks use exact arithmetic for the representation and the verifier.

```sh
python -m certainty.audit
python -m certainty.refit
python -m certainty.boundary
python -m unittest test_span
python roadmap.py next development.jsonl
```

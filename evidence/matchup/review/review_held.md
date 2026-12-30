# Replay of successive construction and deployment

This check uses the held, rivals and training archives. It loads no learner
or evaluator modules. It reuses the earlier pilot reviewer's schedule and
law generators, blind design check, elementary controls, discrete emitter
and D01 interpreter. New code checks the weighted compiler, projection
paths, learned outputs and summary statistics. The pilot information-limit
calculation was a separate task by this reviewer. No held model, buyer or
deployment in this comparison was implemented by this reviewer.

## Coverage

The reader regenerates the changed and control laws at every group. It
checks all design menus and information scores, the chosen offers, signed
answers, sealed log and passive continuations. The prefixes are 0, 1, 2,
4, 8, 16 and 32. The tie determines polarity except that zero queries use
the specified default. It checks all protected branches and the blind
substitution, including when earlier measurements already fit the old
counter. Question generation and old-model protection are shared across
methods.

The projector check uses a separate derivation. Expand an interaction
between two fair bits in the centered sign basis. It contributes two
linear terms and one degree-two term, each with coefficient 1/4. Different
sites have distinct degree-two terms, and the two independent plans double
all covariances. Hence the design Gram matrix is the bit incidence product
plus the diagonal event counts, divided by eight. After Cholesky
factorization the reader projects out existing terms by QR. It checks the
gain of each winning pair against all admissible pairs, including grouped
exclusions. It recomputes weights by least squares and checks the loss
for the models whose real-valued heads are available. Numerical ties
allow any maximizing candidate within the stated code tolerance.

All sparse paths are checked for legality and quantization. The reader
reconstructs all weighted D01 bytes from integer specifications using
matrix products to make the local tables, then runs the serialized
programs on the 1,024 newly generated comparisons per case. It compares
the terminal bit to a separate direct signed dot product, verifies
hashes, fitted polarity, fresh grades, node and byte counts, and checks
the exact deployment restored after both intervention targets are
identified. It verifies preservation at 32 of every 16-prefix deployment.

## Scope

The optional checkpoint run uses the archived file digests and trusted
local tensors. It independently reconstructs the recurrent estimates for
all policies from the signed inputs, compares every output digest, and
checks the dense and first-round exports as well as sparse selection.
The archive-only run checks observed inputs, recorded sparse paths and
deployed graphs. Real-valued forecast outputs are represented in the
archives by hashes, so this mode cannot verify their numerical values,
the trained ranking optimum, or dense export derivation. The two runs
produce the same deployment summary.

The reader rechecks library, ridge, beam and random controls, inverse
compatibility and the weighted competitor's recorded validation decision
and compression. It does not refit the posterior estimator, recompute
the support counts or reproduce learning. Timing and memory totals are
reconciliations of recorded values. Hashes test consistency. They do not
prove chronological execution or separation of the processes by themselves.

The blind network receives original-rule replies. The common external
safeguard still checks real replies and may protect the old graph. Thus
the full blind arm retains that source of information. Every 32-cap
comparison uses the unsuffixed rolling graph frozen at 16 on its left.
A method suffixed 32 uses the later rebuild. The 32-cap curve point also
uses the rebuilt graph. Counts of protected or eligible edits at each
cap refer to that cap's fresh construction.

## Results

All 128 cases passed the run with local checkpoints, including 3,840
neural calls and recorded paths covering 36,207,360 candidate choices.
The 12,416 completed grade records reconciled to 4,991 distinct programs
counted within scoring batches and 112,437,248 token evaluations. The
reader checked eight tables, sixteen learning curves, and all 284 paired
intervals, using a direct convolution for the exact bootstrap distribution.
Eight unit and mutation tests passed.

| Independent wins out of 16,384 | Same shift | Handoff |
| --- | ---: | ---: |
| Old rule | 13,178 | 13,291 |
| Rolling frozen at 16 | 13,910 | 13,751 |
| Largest term removed | 13,675 | 13,654 |
| Smallest term removed | 13,873 | 13,743 |
| Posterior projection at 16 | 14,186 | 13,935 |
| Compressed projection at 16 | 14,075 | 13,816 |
| Rolling rebuilt at 32 | 14,218 | 13,935 |
| Posterior projection at 32 | 14,622 | 14,150 |

The larger cut reduced aggregate accuracy more than the smaller cut in
both changed families. All 64 changed recipients passed the safeguard at
both caps and all were eligible for an active edit. The learned paths
improved on the original rule, but the conventional projections had more
correct decisions in both changed families. Every changed rolling program
changed bytes when rebuilt from 32 observations. The repeated test
questions are paired within each history. Eight histories give limited
precision and the simultaneous intervals for these main contrasts span
the full difference range.

## Reproduction

Run from the evidence directory with Python, NumPy and the adjacent
pilot review module. The optional checkpoint command also needs Torch
and the original local model files. Single-threaded floating-point
execution and input layout matter to the exact forecast digests.

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python matchup/review/test_held.py
python matchup/review/verify_held.py | cmp - matchup/review/result_held.json
python matchup/review/verify_held.py --cache matchup/.cache | cmp - matchup/review/result_held.json
```

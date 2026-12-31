# Exact goal-law coverage after cold selection

The [evaluator](exact_goals.py) reconstructs all [cold proposals](proposals_check.md) before generating any evaluator-side slot assignments or target expressions. It uses the same frozen graphs and each candidate's own refitted reversal. No additional observations or changes to the ordering are allowed. Every quantity below is conditional on the 16 actual development groups. It averages over the stated distribution of goal expressions, without averaging over new devices.

## Counting the words

For one read key, let the true slot accept writes from \(n\) keys and a candidate slot accept writes from \(m\) keys. Let \(k\) keys occur in both sets. In a random explicit submission the counts of keys affecting neither, truth only, candidate only and both are respectively

\[
21-n-m+k,\qquad n-k,\qquad m-k,\qquad k.
\]

Start with both memories at zero and maintain 49 integer counts indexed by the two values. For each of the seven possible amounts, move each count using the indicated Last or Total updates independently on either side, weighted by the key counts above. A common key submits the same amount to both memories. A final reader depends only on these two slots. The display reset before that read discards all earlier displayed arithmetic. The initial rating thus integrates out. The counts sum to \(147^h\) after \(h\) explicit submissions.

With equal orientation, demand equal final defaults except under floor mean, which compares both defaults after integer division by two. With opposite orientations, demand a sum of six after the applicable transformation. This follows because the other six diagnostic operations are either the identity or the complement. Multiply the valid count at length \(h\) by \(147^{10-h}\) and sum across all 21 readers and the four prescribed lengths. The [receipt](exact_goals.json) reports exact numerators, with common denominator \(4\times21\times147^{10}\). No discretization or sampling is needed for the law score.

## Conditional expected final matches

Local search averaged over Last and Total. Each cell is a percentage.

| Buyer | Budget | Selected | Best exact tie | Best paid fit | Best in pool | Standard prior | Larger prior |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Information | 16 | 36.10 | 48.39 | 48.39 | 48.54 | 42.39 | 43.18 |
| Information | 32 | 44.51 | 56.84 | 57.35 | 58.41 | 47.67 | 47.64 |
| Cluster | 16 | 35.36 | 47.64 | 47.64 | 48.56 | 42.72 | 42.40 |
| Cluster | 32 | 52.66 | 65.15 | 65.15 | 65.19 | 58.34 | 58.43 |
| Fixed | 16 | 35.36 | 47.64 | 47.64 | 48.56 | 42.72 | 42.40 |
| Fixed | 32 | 44.70 | 58.38 | 59.21 | 59.52 | 51.63 | 51.98 |

The empty graph averages 44.29% in all six rows. On Information at 32 the apparent best-in-pool rate on the 128 goals per device was 62.94%. Choosing the highest sample performer per device and measuring it on the complete goal law yields 55.48%. The actual law maximizer reaches 58.41%. A difference of 12.33 percentage points from the selected graph to the best exact tie remains even after averaging out test expressions. This identifies room within the sampled pool. It does not give a prospective selector. Every maximum uses information available only to the evaluator.

The last two receipt columns measure law accuracy of the earliest observed sample winner in the full pool and within the exact tie. Frozen control and prior programs are scored as recorded. The prior solvers' nominations are inputs to this comparison. The independent reader shares the compiler and proposal noise as documented in the cold check. It does not certify generalization to new devices, assess training, or authorize a gate decision.

```sh
OPENBLAS_NUM_THREADS=1 python -B -m unittest prefill.review.test_exact_goals
OPENBLAS_NUM_THREADS=1 python -B -m prefill.review.exact_goals prefill/.cache | cmp - prefill/review/exact_goals.json
```

The three fixtures check identical programs, empty memory, a closed form for Last and Total versus an empty slot, symmetry and an invalid overlap. The complete check used about 57 CPU seconds, including proposal reconstruction.

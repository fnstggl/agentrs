# D09 delayed evidence reconstruction

Internal review of `4ccae8cc` and the generated `late.jsonl` and
`postlate.jsonl` in `interlock/`. Run from `evidence/` with one BLAS thread,
Python 3.12 and NumPy 2.5.4. Use `python -m interlock.review.delayed_check`
and compare stdout with `delayed_result.json`, then run
`python -m interlock.review.test_delayed_check`. Repeated reconstruction
matched and nine in-memory corruptions failed their intended checks.
About 9.4 CPU seconds per full reconstruction and 1.4 for corruptions.

## Resume and common prefix

The first six groups match all six stopped-file digests exactly. The
changed assertion was necessary. Group 26 side 1 for both laws had
7,386 compatible programs after 24 and 7,026 after eight synchronized
neutral inputs. These inputs still leave both structural laws possible.
They eliminate some nuisance programs. The diff changes this assertion
and verifies neutral answers. It leaves the comparisons unchanged.

I reconstructed 32 paired paths per learner. All branches match through
16. The late, alternate, suppressed and neutral paths share inputs,
responses and selections through 24 within each recipient. Latch and
reset use the same commissioning stream for the same group and side.
The sides have distinct tapes. All first contradictions of the baseline
occur after 24. Seven occur on 25, eleven on 26, four each on 27 and
28, three on 29 and one each on 31 and 32. Group 20 reset side 0 had
none and stays in the totals.

## Delivered performance

The checker reuses the existing independent bitset and serialization
readers. It derives choices from prefix-only compatibility masks, ranks
and posterior medoids using recorded practice priors. It checks all
traces, candidate work, graph hashes, heads, packed predictions and grades.
Each graph receives the same original 32-row head refit. The suppression
and alternate branches intervene on structural selection only.

| Class, 2,048 held decisions | Frozen | Original late | Posterior late | Best conventional |
|---|---:|---:|---:|---:|
| Latch | 1,008 | 1,263 | 1,587 | 1,657 |
| Reset | 1,734 | 1,568 | 1,708 | 1,766 |

Pooled and batch recovery tied the corresponding late algorithms. Replacing
the final eight offers with their paired alternatives changed predictions
in 32 original and 28 posterior deployments. Withholding them changed 31
in each. Both learners use the evidence. Neither has demonstrated a
revision advantage across both classes.

For recipient binding I enumerated the host's possible assignments under
the correct formula and polarity. Twelve cases have a second compatible
wiring with different future output. The reported wiring and first disagreement
verify on each one. Correct-fragment rebinding scored 3,080/4,096 and full
wiring 4,023/4,096. At group 23 latch side 1, the eight labels are constant.
Even the full wiring fitted the constant head and scored 55/128.

The verifier did not regenerate training priors, independently measure
service time, prove process isolation or reconstruct a confirmation panel.
The 320 units describe the complete observation entitlement including
common refit. Control selection prefixes differ. Shared branches and replay
cannot be counted as separate purchases. This is a development diagnostic.

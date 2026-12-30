# Internal differential review of the graph editor

From `evidence/` set single-thread BLAS, `PYTHONPATH=.` and pipefail.

```sh
python morphism/review/editor_review.py | cmp - morphism/review/editor_review.json
python morphism/review/test_editor_review.py
```

A scalar implementation independently enumerates eligible commands and
recomputes successor tables, lamp counts, visited states, inherited
errors, nonmodal observations, all 32 features and immediate and delayed
returns. The code imports the implementation under test for differential
comparison and the practice generator for 16 larger fixtures. It checks
every first and second opcode through D03, including sequential application
from the starting graph. It does not verify training, learned ordering,
selection on held data or gate status.

## Checks

* Exhaust all pairs of two-state tables on two active commands, resetting
  the other two commands, and all four common binary lamp assignments.
  Use every active word of length one and two for paid evidence and
  mixed-length terminal probes. Across 1,024 cases all 984 first and
  1,448 second commands matched. Of 476 tied improving continuations,
  206 offered different terminal returns. The averaged credit matched.
* All 16 four- and five-state practice fixtures matched on 166 first
  commands, 1,112 second commands and 37 ties retaining the incumbent.
  Empty slates remained in the sample. Utility-only perturbations over
  these and the three small renaming fixtures preserved the first
  commands and all features in 175 comparisons. Changing utility labels
  before the terminal observation changed no credit. Changing the final
  label changed 167 credits.
* Two initial issues were corrected before the reported differential.
  Unequal-length terminal probes now use each word's final valid
  observation. Equal lamp and outgoing rows produce a single copy opcode
  with donor features pooled across every equivalent index. The six
  regression tests cover these boundaries, invalid opcodes, initial
  conflict with no editable predecessor, and deliberate corruption of
  a feature and both returns.

## Renaming and ties

The reset state stays at zero and the reserved new-state slot stays
last. All other original state names, four command names and four lamp
codes can be permuted. On each of three three-state fixtures enumerate
2 × 24 × 24 maps. After matching by the complete transformed opcode,
all 10,368 first-action feature vectors agreed bit for bit. A further
64 practice permutations gave 664 matching feature vectors.

On the first fixture the payoffs also agreed for every map. On the
second, 1,728 of 3,456 action payoffs changed. The historical D06
readout chooses the smallest numeric lamp on a tie, including states
with no observations. Relabeling the vote counts first predicted each
change. Eight practice action payoffs also changed for this reason.
The nonmodal feature treats all tied modes equally and stayed invariant.

The third fixture has three identical outgoing rows [0,1,2,0] and
lamps [0,1,1]. The new behavior redirects command zero from reset to
state one. Observe single commands zero, one and two and test zero.
Direct destinations one and two have identical features. Picking the
first maximum of the delayed return changed the mapped destination
under 576 of 1,152 renamings while leaving credit unchanged. This is
a tie-order witness, independent of any trained score. Equivariance
of features does not guarantee equivariance of deployed tie decisions.

The comparison assumes valid typed public inputs. A first conflict at
reset has no preceding transition. Under the inherited-lamp search the
editor emits no command in that case. A separate fit may still solve a
recoding. The first-step no-op is the return baseline. Its value is zero
and the editor emits no separate first-step feature vector for it.
A second edit must strictly reduce inherited conflicts. Empty slates
and negative estimated gains require explicit handling downstream.

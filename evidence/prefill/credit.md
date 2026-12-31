# Diagnostic for learning joint effects

Train only the procedure for **proposing** assignments, leaving
[selection](binding.md) fixed. One exploratory history. Stop and
resume the measured joint run at update 50. Reexecute it separately
from reset. One Adam step at 0.003 on each consecutive block of 20
investigations, norm clipped to two, seed 16996350. All 500 updates
count including unsuccessful predictions. No tuning on the screen.
The same frozen model processes every device and both update laws.

For each writer-reader pair encode the seven local signals under
each mode, rescaling the log ratios, counts and surprise. Use a
24-wide representation. Compute the sum and co-occurrence of
messages across writers to assess shared reader behavior, and
transpose the construction for writers. Refine edge features twice
using messages averaged by predicted peer probabilities. Use one
shared update across the two rounds. Score pair relations from the
result. Use independent link log odds before a measurement as a
reference score. For readers the prior match chance is 2/(width−1).
For writer similarity use 1/slots as a reference, an approximation
under full coverage. Fit residual logits using mean binary log loss
of observed future effects plus half the mean for each direction
of conditional interchangeability. Exclude comparisons to self.

* Live is this procedure. Individual zeroes cross-edge messages
  and relational input, and emits no pairing preference. Blind
  keeps exposure counts only. Shuffled rolls the whole effect grid
  by ten within each block before both losses. Include the unchanged
  untrained network. Keep mask, input sizes and indices public.
* Deploy all four live checkpoints and the final three training
  controls in the original decoder. Clip logits relative to their
  references at ten. Predicted link and reader relation scores are
  shared across both law proposals. Evaluate fit and break ties by
  the original mode-specific rule. Every schedule, no extra probes.
  Keep all incumbent grades. Record timing even on direct cases.
* First ask if live improves proposals and fresh hits on both
  information-schedule changes versus untrained, blind, individual,
  shifted feedback, random and local. Also check the constrained
  solver at both scales and **all** baselines at both budgets. Report
  cold 32 and refitting frozen 16 separately. Missing gains or ties
  veto escalation. The sample cannot establish promotion or lack of
  statistical effect. Use generation, survival and ranking diagnostics
  to choose the next intervention.

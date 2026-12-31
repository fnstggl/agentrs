# Delayed credit for paired proposals

Appendix to the [joint screen](joint.md). Observations and commitments
are being collected. No fitted weights or deployed joint outcomes
have been consulted. Use one fixed training pass, beginning from
PyTorch seed 15096350. Save the initial model and snapshots after
100, 1,000 and 10,000 investigations in groups of 20. Shared scoring
network with hidden widths 64 and 32, SiLU activations, one logit,
Adam at 0.003 and gradient norm clipped at 2. No tuning or dropping
easy, ambiguous, signed or zero-return cases. Stop the live process
after 1,000 and check all parameters and objective values against
uninterrupted training.

Use a listwise target proportional to exp(8h + 4t), where h is the
fraction of 128 correct future replies and t is the fraction of
16 correct future terminal replies. Every joint program's sign comes
from the first 16 logs only. The shuffled-credit control independently
permutes the targets within each investigation using a dedicated
stream indexed by investigation. The same input partition
is available to all scorers.

* Static features describe edit sites, wiring, operator and channel
  overlap with parent terms. Blind masks all other features. It can
  exploit the common proposer, including any information passed on
  through the selected expression list.
* Measured features use the two individual executions, including
  absolute error and exact matches, early and late effects, response
  changes and relative improvement. The separate model adds two
  network scores, zeroing the other site and all interactions in
  each. It sees all of the single-site measurements.
* Joint features use only the additive forecast and overlaps of the
  two individually measured perturbations, such as cancellation and
  coincidences at the same tick. They get no joint execution hint.
  The live and shuffled models have identical measurement access.

Use the four controls at final experience, each live checkpoint,
random order (NumPy default_rng(15296350) at the start of each case,
one permutation per site pair), sums of marginal losses, additive
absolute error, single-only and exhaustive execution. The fourth
control, initial weights, is the zero-experience checkpoint. Scores
use stable descending order then ascending proposal index. Include
the previously locked conventional local and full-prior results at
both deadlines. Replay the same trained selector from scratch for
identity. Keep ordinary full joint enumeration eligible irrespective
of costs. This is one diagnostic history with a previously inspected
pilot. No claim of reliable superiority or gate inference.

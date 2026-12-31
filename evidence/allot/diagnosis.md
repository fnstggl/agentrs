# First allocation writer learns the progress equations, loses on dense bindings

D09 development only. The sparse practice produces two usable
calculations from terminal prices. The proposal procedure learns
to combine several ambiguous comparisons. It improves markedly on
the fixed block schedule. It loses to the conventional conditional
integer estimator, particularly on adaptive evidence. Keep that
competitor. No promotion. No late revision or transfer conclusion
from a frozen graph.

## Capability and its source

The [local search](learning.md) used a supplied eight-cell
geometry, four facts about each cell and a small threshold grammar.
After the first ten catalog investigations, marginal price fits
selected the two formulas below. Write F for compatibility, U
for old above-diagonal progress, L for new progress to the left
above that diagonal, G for a full diagonal and D for the old
diagonal. On reachable states the selected updates are

    D + 1{ F + U + L ≥ 1 }
    D + 1{ F + U + 2L + G ≥ 2 }

The first supports skipping. The second enforces strict service
of the queue. [The independent reader](review/learning_check.md)
reproduced all 336,000 prices and 2,835,000 computations on
the mixed catalogs. Three formulas implement the second behavior.
The 150 truth functions have just 31 distinct answer arrays here.
Which equation the host actually used cannot be inferred from a
tie. The earlier hand-coded rival already has both behaviors.

A shared recurrent estimator with 1,315 trainable parameters
learned to contribute signed evidence to a single joint direction.
From 3,600 reserved comparison prices it predicts 2,807 correctly
at initialization and 3,043, 3,177, 3,210 at 100, 1,000 and
10,000 prior investigations. A single pass gives 2,889 and a
signed vote 2,898. Rotating credit gives 2,328 at 10,000. There
are 80 repeated pair values among 72,000 training targets and
eight among validation targets in the same episode. Removing the
eight only as a diagnostic gives 3,202/3,592 for trained and
2,799/3,592 for initial. No practice mechanism has more than six
active weights per side. All pilot changes have seven or eight
per side. No case was filtered.

## Real deployment

Each cell gives hits in 1,024 goals at the freeze, the same
graph with new rates, and a new fit on all observations.
All buyers were designed outside training. Same-buyer comparisons
use identical ordered receipts. See [the full report](report.json)
for controls, failures, rates, all group scores, first crossings
and capped charges.

| Buyer and solver | Queue | Flexible |
| --- | --- | --- |
| Blind uniform, learned | 156 / 171 / 204 | 196 / 172 / 232 |
| Blind uniform, annealed center | 329 / 264 / 501 | 357 / 250 / 456 |
| Blocks, initial with induced rules | 180 / 181 / 194 | 106 / 115 / 92 |
| Blocks, learned | 527 / 416 / 644 | 516 / 350 / 660 |
| Blocks, integer posterior | 538 / 428 / 668 | 574 / 387 / 688 |
| Active, initial with induced rules | 135 / 137 / 127 | 61 / 58 / 33 |
| Active, learned | 292 / 177 / 145 | 375 / 122 / 71 |
| Active, current-row cut | 62 / 66 / 65 | 144 / 131 / 87 |
| Active, integer posterior | 660 / 267 / 948 | 686 / 170 / 947 |

On active evidence the learner earns 15.33 and 30.66 additional
points over initialization at 16 but loses 35.94 and 30.37 points
to the posterior. Frozen versus cold posterior gives −75.29 and
−80.57 points. Every live Aligned, Reverse and Binding decision
clears all goals. The sham and restored structures exactly preserve
predictions. Cutting the predecessor hurts at 16, but the frozen
Flexible cut actually gets nine more hits. Byte lengths can differ
slightly because node references are decimal. Operator counts
and register counts agree. The constant rule control erases
sensitivity to every proposed direction. The rotated equation
mixture still includes the successful skipping equation.

There are only eight independent paired groups and one practice
history. Across the first 47,585 contrasts the simultaneous
two-sided 95% Hoeffding radius is 1.902 rounded up in fractions
before clipping. No positive lower bound or two-point safety
claim. Checks of the earlier searches are in
[deployment](review/check_locked.md), [work](review/check_profiles.md)
and [crossed corrections](review/check_hybrids.md).

## Failure and next intervention

The posterior's early choices match all 128 initial counts per
changed stratum and only 23 Queue and 20 Flexible later counts.
Refitting the wrong counts shrinks the slopes. On the active
buyer the learned model's [geometric check](drift.json)
recovers all price counts from the preliminary grid at every
tested prefix of eight or more. The final four probes have
mean absolute normalized score margins .053 and .039, versus
.870 on blocks. The learned plane's complete pair agreement
falls from .840 to .776 and from .873 to .839 after the later
active evidence. The posterior reaches .984 and .989 there.
Blind uniform lists also expose the cost of compressing many
comparisons into just three marginal cues. Test a joint uncertainty
update that can temper evidence near an already inferred boundary.

These results include all medium and high practice checkpoints.
10,500 investigations including diagnostics cost 3,967,219
actions, 16.775 CPU seconds for generation, 2.416 for local
discovery and 9.265 for preparation of comparison arrays.
The 10,000 trained optimizer used 37.395 CPU seconds. Training
and the 500 check cases share no mechanisms exactly. The
adaptive challenge cost 93.985 to buy 40 investigations and
142.954 to fit its 80 graphs. The active learned suite cost
21.64 for all exports and 41.20 to judge. The report lists
other arms. These clocks omit startup, build, some storage and
verification. No total-efficiency result.

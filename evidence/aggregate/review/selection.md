# Independent replay of the discrete editor

The [reader](selection.py) checks the seven procedures on all 16 groups, five categories, two locks and three grades in the [transfer experiment](../intervention.md). It needs the regenerated integrated observation records, checkpoints, training logs and transfer records. It reads those files without running the buyer, optimizer or production selector.

From the evidence directory run

```sh
python -B -m aggregate.review.selection aggregate/.cache | cmp - aggregate/review/selection.json
```

## What was checked

* Verified source and parameter keys, the 560 deterministic case records and the observation prefix hashes. Regenerated each system, initial coding, every paid reply, unlabelled proxy words and held words separately. The early calculation gets exactly the first 16 rows. Every early and later proxy digest matched. Proxy and scoring words were disjoint.
* Reconstructed the 2,652-column design by propagating individual stored bits forward. Computed the Gaussian predictions separately. The neural paths use the saved parameters and shared `credit_map` forward computation. Direct forecasts, rounded count strings, absolute losses and squared errors matched.
* Checked all 22,400 choices against every eligible feature, including the incumbent for replacements. This gives 59,075,520 candidate fits, or 59,057,600 alternatives excluding the incumbent. A further 1,476,888 full independent solves covered every candidate of all 560 group-zero select and store decisions. Every reported improvement matched a direct before-and-after refit. No alternative lay within 1.1×10⁻⁹ of a distinct winner. None of the required additions increased proxy error.
* Reconstructed each D01 graph from the selected predicates without using the production compiler. All 1,120 digests and byte counts matched. The shared D01 VM and batch evaluator executed the rebuilt bytes. The reader checked every packed emission on paid and held traces against direct forward evaluation, covering 2,437,120 time steps. It independently refitted all 1,680 heads, reusing the early bytes for the later frozen grade. All weights, measured hits and held predictions matched. The unchanged and inverted controls agreed after decoding in all 336 paired grades.

For each incumbent matrix X the independent fit solves the constrained normal equations with a row and column of ones for the sum constraint. The linear term of the common ridge prior is constant on that plane. For all alternatives at once, the reader borders this system by the candidate's cross-products and solves the added coordinate by the Schur complement. It evaluates the resulting full weights against the proxy Gram matrix. Group-zero checks construct the candidate-specific matrices afresh and solve them directly. Neither calculation calls the production block update. The tolerance on squared error is 3×10⁻⁸ for the all-candidate differential and 2×10⁻⁸ for decision gains. Head tolerance is 3×10⁻¹⁰. Exact strings and program hashes require equality.

## What the changed selection achieved

The table reports exact counts out of 4,096 held words per category. Frozen uses the first graph with a cold readout from all 32 purchases. Direct forecasts are rounded before projection into a D01 graph.

| Category | Forecast source | Direct 16 | Direct 32 | Graph 16 | Frozen | Rebuilt |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Select | Gaussian | 1,432 | 1,740 | 1,385 | 1,499 | 1,580 |
| Select | Shuffled | 1,193 | 1,193 | 1,254 | 1,287 | 1,259 |
| Select | Live | 1,432 | 1,817 | 1,400 | 1,497 | 1,748 |
| Store | Gaussian | 1,597 | 1,692 | 1,430 | 1,450 | 1,548 |
| Store | Shuffled | 1,269 | 1,271 | 1,301 | 1,317 | 1,380 |
| Store | Live | 1,599 | 1,849 | 1,431 | 1,463 | 1,536 |

At both locks each of the 32 changed devices had a different final set of predicates under live versus Gaussian and live versus shuffled. The first differing decision used the same feasible set. Later edits can present different remaining candidates. The paired effects include that path dependence.

Against Gaussian, the select rebuild repaired 630 held errors and introduced 462, winning in 14 groups and losing in two. The store rebuild repaired 746 and introduced 758, splitting the groups eight to eight. Its direct forecast advantage of 157 exact replies became a deficit of 12 after projection. At the frozen grade the corresponding live advantages were −2 select and +13 store. Against shuffled feedback the live rebuild gained 489 on select and 156 on store. The [receipt](selection.json) includes the other checkpoints and controls.

These are contrasts on common development tapes with one training history per mode. The check takes the saved networks as given. It does not establish learning across initializations, certify original process isolation or timing, or verify how acquisition chose the words. D01 bytes were reconstructed against their archived hashes. No historical binary artifacts were needed.

# Direct posterior comparison and its integer projection

This additional control uses the [registered procedure](phase_relation.md). The new function recreates the entire original [Phase fit](phase_notes.md) from scratch, including its draws. It takes only the measured prefix and displays. No buyer is called. Its mechanics, orientation approximations and limits carry over. The comparison head and integer relative graph family are supplied to this control.

From the evidence directory, with the original solver source and library present, run

```
g++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC survey/phase_relation.cpp -o work/.cache/survey/phase_relation.so
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m unittest survey.phase_relation_tests
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m survey.phase_relation_tests
g++ -std=c++17 -O2 -ffp-contract=off -fsanitize=undefined -fno-sanitize-recover=all survey/phase_relation_invariants.cpp -o work/.cache/survey/check_projection
work/.cache/survey/check_projection
```

`survey.phase_relation.solve(x,y)` returns three specifications and a common cost record. The Phase field provides an identity check. The two new outputs for a spatial case each contain 576 signed site estimates, seven thresholds and a four-integer temporal code. A control retains its original specification. Charge the entire common fit even for a single comparison arm, then charge the relevant export. The fitter returns no per-query or pair table.

## Conditional projection

Let each model output the bit for a change of material. For an unordered endpoint pair with additive motion weight w, the gain in conditional expected correct readings from predicting a change instead of equality is w times the sampled probability of different signs minus w times the probability of equal signs. Evaluate this directly from the 900 Phase fields. The summation includes both recording regimes and averages over all possible launches. A zero displacement always matches, so its error contribution is zero. The unrestricted comparison number adds every positive gain to the equality baseline. It is an internal optimum under the finite ensemble and rule only. It gives no bound for the real sensor. The motion and averaging claims concern the ordered public goal law and use no scored goal.

For the conventional prior arm, orient all samples consistently with the selected Phase sign at the representative of the first measured component. Average signs. Quantize unknown absolute expectations upward in thirty levels, retaining zeros. Use the known sign-correlation distance thresholds [635, 532, 399, 216, 97, 10, 0]. Under both new methods every measured site gets magnitude 31 and exactly the Phase sign. Whenever at least one endpoint was measured, predict ordinary sign disagreement with zero treated as nonpositive. This preserves every Phase training reply.

With two unknown sites use a strict product test. The integer projection tries twenty initial settings including the prior and the original binary field with zero thresholds. It performs up to 24 sweeps per start. Given all other parameters, each neighbor requesting change contributes its gain on a single interval of the 61 allowable integers. Accumulating interval endpoints scores all alternatives for one site. With fixed sites, a negative product contributes its gain to one distance bin until the threshold reaches the magnitude of that product. A reverse histogram scores all 901 thresholds per bin. Alternate these exact coordinate updates and retain the best encountered program. The search is local and the conditional objective uses finite samples. The optimization cannot force an improvement on held readings.

## Checks and limits

The native fixture compares the internal objective with direct averaging over synthetic signs. It tests coordinate optima against enumeration of all 61 values and all 901 thresholds. The Python fixture checks signed replay, unchanged simple controls, equality of Phase specifications and work, measured signs, public fixed thresholds, D01 execution at every paid position, and held performance. The fixture receipt includes the cost of the full solver plus all three exports and serialization. Largest measured cost was 1.450 CPU seconds. Peak memory was 94,008 KiB. Relative programs used 58 or 59 instructions, four cells and 18,568 or 18,569 units.

The twelve disjoint-schedule tests reuse two synthetic maps across policies, caps and schedules. They are checks of computation, not independent evidence of transfer. The projected control improved on Phase at eight endpoints and lost at four. Changes ranged from −40 to +77 correct replies out of 3,072. The largest loss was Run on an independent history at 32. The motivation came from prior aggregate development findings. No development records entered implementation, fixture checks or tuning.

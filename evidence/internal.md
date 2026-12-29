# Localizing a change from end-to-end measurements

[Locked design](internal_plan.md) · [Program synthesis and acquisition](internal.cjs) · [Caller](internal_panel.cjs) · [Evidence](internal_results.json) · [Checks](internal_audit.json)

**Internal repair passed. The experiment-selection rule failed its separate test.** This is adaptation to a new operating condition on previously calibrated simulated devices. The new phase receives only external inputs and final output values. The underlying device is familiar. The learner previously paid for 2,144 historical observations and 148 measurements on this device, including component access.

Across 96 histories, each hidden perturbation acts at two alternative internal sites with identical eight initial responses. The learner observes no site labels. It proposes executable additions at each location and revises their probabilities after buying measurements. The change is a saturating interaction absent from the learner's expression grammar. After eight purchases the chosen depth matched 90/96 middle and 84/96 deep changes. Crossing the two sets of replies for selection while retaining the true replies for refits gave only 14/192 matches. With an exact inherited graph the match count was 169/182. This does not identify a unique physical cause or establish unrestricted invention.

| Method | After 4 purchases | After 8 | Selected graph refit at 32 | Correct source depth |
|---|---:|---:|---:|---:|
| Internal rewrite | 0.02154 | 0.01382 | 0.01330 | 174/192 |
| Fixed perimeter grid | 0.02443 | 0.01672 | 0.01554 | 143/192 |
| Variance buyer | 0.02300 | 0.01482 | 0.01397 | 169/192 |
| Correct output | 0.03072 | 0.02702 | 0.02303 | 86/192 |
| Correct output on same purchases | 0.04231 | 0.03156 | 0.02267 | 100/192 |
| Cross replies | 0.02925 | 0.02958 | 0.02595 | 14/192 |
| Keep original | 0.03044 | 0.02751 | 0.02466 | none |

The matched output control can read exactly the same estimated internal features, but adds its correction after the computation. Modifying the internal signal lets later nonlinear operations respond to that change. The paired mean error reduction over the output control with its own purchases was .01320 [.00948, .01744] at 16 rows and .00973 [.00709, .01257] at 32. On identical purchases the reductions were .01775 and .00937. Amplitude and affine output weights were refit from scratch, with source calibration held fixed. Starting a new structure search at 32 still won by .00084 [.00017, .00161].

Stable controls were left untouched in 83/96 cases. Mean stable error was .0094 versus .0092 without edits, within the .005 allowance. The information buyer won versus fixed probes on final error but did not demonstrate a reliable gain on the full curve or versus maximum variance. Keep the simpler buyer in comparisons.

## Why the learner still fails

The first purchase raised mean error from .02324 to .03845. Just refitting the old readout accounted for part of this, with early structure selection costing an additional .00457 versus keeping the old graph on the same data. Only after four new responses did average error fall below the starting point. Five incorrect inherited graph structures had mean final error .11417 compared with .00830 on 91 exact histories. They account for 43% of final squared error. This association could reflect task difficulty. Intervene by allowing the eight new responses at zero control to revise the inherited graph before splicing.

## Verification and limitations

Run node internal_check.cjs on internal_0.jsonl through internal_23.jsonl in numeric order into internal_check.jsonl, then python audit_internal.py. The [checker](internal_check.cjs) replayed the crossed and restored choices and independently evaluated each exported splice and fresh readout at every prefix. The [audit](audit_internal.py) rebuilt the paired comparisons, counting twins as one history. All 27,264 numerical checks matched within 9e−16. Shared host and source recovery code limit independence. Elapsed worker sums under concurrency were 68 seconds for source reconstruction and new environments and 98 for the panel including all arms. These exclude historical training, prior testing, pilots and verification. No general efficiency or recursion conclusion.

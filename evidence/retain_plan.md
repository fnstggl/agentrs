# Does an early commitment destroy the value of a new measurement?

The [previous study](motif.md) made its worst relative prediction after one purchase. Its buyer already consulted many hypotheses, but deployment picked a single graph by posterior mass and a single amplitude by penalized residual. Test that decision on new settings (81251337) on the same 96 calibrated sources, 1100 through 1195. The two-device pilot is excluded. No change to practice, grammar, buyer or query generator. Give all policies the original eight neutral observations. Query error means squared error on 96 fresh noisy observations. Units of inference are histories, with equal weight for familiar and logarithmic changes within a history. Stable and misleading cases are separate. A single 24-offer pool supplies eight adaptive purchases. At 1, 2, 4 and 8, export the unedited graph, highest-mass edit and distinct edits at 32 equally spaced quantiles of cumulative posterior mass in enumeration order. Refit without search coefficients. Recompute probabilities using the original priors restricted to this set. Predict by averaging over edits and amplitudes. For the cold score keep the final set and refit with all 32 labels. These include the purchases.

Compare at the same purchases to a single edit and fitted amplitude (map), one selected edit averaging amplitude (hardTree), averaging edits with their individual best fitting amplitudes (hardScale), the unchanged graph refitted (keep), and halfway from prefix predictions to map (half). The half control at 32 still uses prefix predictions. Compare whole policies to 12-history practice (early), untrained grammar (old) and fixed grid buying. The larger export spends more computation than a single graph. All have the same number of observations at each corresponding fit. No claim of equal training cost or compute.

## Locked tests

Use 10,000 paired history resamples stratified by timing family. A positive contrast needs a positive lower 95% percentile bound, positive means in both timing families and a positive mean after dropping the largest win. No multiplicity correction. These are development decisions.

* First purchase passes if joint beats the prefix, map, half and hardTree on related changes and improves the prefix mean in each related family.
* Credit for averaging amplitudes additionally requires beating hardScale. Credit for additional practice requires beating both old and early joint at one.
* Sustained advantage requires beating map and the prefix after 2, 8 and the cold refit.
* Protection requires upper bounds on harm versus old joint below .005 for misleading and stable at 1, 8 and cold.

If the first gate fails, check whether uncertainty in the source readout rather than the splice explains the loss. If protection fails, test extension beyond a committed prior with the same observations. Retain negatives.

Run from evidence with Node 24. For each j from 0 to 23 run `node retain_panel.cjs history_j.jsonl > retain_j.jsonl` substituting the integer, then `node retain_read.cjs > retain_results.json`. The original pilot input is probe_pilot.jsonl.

# Fresh test of the conditional simulator

Lock before generating any evaluation recipient or choosing its question. Base operations on histories 0..15 with origin 9552000 can be learned before locking. No additional policy fitting or tuning. Use the previous chain generator and 16 independent synthetic operation histories, four problems per history, first two open and last two with an input dependency. The generation procedure and underlying operation families are familiar. The problem instances and learned operations are fresh.

The live policy updates the distribution over all 4,000 candidate programs separately for each of twelve predicted replies per offer and selects minimum predicted error. Purchase one label from 48 offers after eight observations. Grade the exported program with a fresh readout on 96 held-out inputs. Verify the live grade with the counterfactual table. Control decisions are frozen before looking at that table. Match input, label and deployment budgets. Give the product and disagreement controls the same candidate set and grade exactly the same one-step joint program decision. Include a separate product run reopening the coarse beam with protection at nine labels. This uses part of the additional available compute. Account for the simulation's extra work separately. There is no claim of equal total compute.

Promotion for quality requires a positive lower endpoint for all three paired gains over product, disagreement and reopened product plus a positive mean without the best history for each. Primary contrast is product minus conditional, at nine rows. Bootstrap 5,000 resamples of histories using seed 233. Preserve all histories, including misses and numerical failures. Report overall and exploratory subgroups. Examine predicted versus actual error and output of the eight-row program refit at nine. Compare forecasts on the same scale including model misspecification and label noise. If unsuccessful drop the current simulator as default.

    python evidence/fork_banks.py operation_cache 9552000 {0..15} > belief_banks.jsonl
    python evidence/belief_trial.py {0..15} > belief.jsonl
    python evidence/belief_trial.py read belief.jsonl

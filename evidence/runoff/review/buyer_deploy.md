# Independent replay from purchased words to deployment

The reader starts from the 400 logged acquisition histories across five buyers and all 16 groups of five laws. The acquisition policy, its training and the origin of the noisy outcomes are outside this check. There are no meter calls or optimizer updates. The reader verifies record identities, reset digests, the menu permutation, prefix order, completion order, costs, selection and every deployment. It uses the earlier independent writer_infer, writer_check, check_flows and check_panel readers, with the separately saved writer tensors. Beam, cost, gate, binding and intervention arithmetic are as in [the writer replay](writer_check.md).

## Two orders

For a chronological word x[j] let p[j] be its unique index in the public practice menu. The proposal network has the actual signed replies and endpoint identities at its allowed prefix. The output mixture w maps 3,240 component counts to a forecast. With table T in fixed menu order the exported estimate is wT. The estimate for purchase j is (wT)[p[j]] by linearity, equivalently w applied to column p[j] of T. The paid selection objective must instead match the actual purchase order at every prefix.

The full replay checks the fixed-menu estimates against independently generated scores and counts. It also permutes the table before predicting for the live writer and checks all 25,600 entries at 16 and 32. Maximum discrepancy was zero. At 16, the 256 following readings per structural law on Delayed contained 189 displaced positions on Direct and 220 on Transit. The corresponding sums of squared forecast errors were 2,048.95 and 1,515.76. A direct array slice without remapping would give 17,747.20 and 37,819.73. The latter is an intentionally incorrect diagnostic. The recorded deployment uses the actual order for selection and fitting, so these numbers show the effect of a hypothetical reporting error only.

## Measurements and limitations

The reader matched 1,920 neural proposals and 160 normal proposals. It verified 66,560 candidate programs and 20,105,280 profile cost evaluations in the shared selection procedure. All 1,120 linked cuts changed count behavior. All 480 linkless controls were unchanged. Shams preserved counts and refits and restorations matched the original bytes. The independent assembly, VM and conservation checks agreed on 9,955,165 valid ticks from 6,051 distinct within-case programs. The 23,920 fits agreed with exact-rational slope calculations within 2.23 × 10⁻¹⁶. The conventional search candidates are taken as given. The audit checks costs at 640 reported profile minima, the choice among four represented laws, 160 posterior heads and all represented local controls. It does not certify global minima or repeat posterior sampling. The solver work counter reflects the declared local search budget checked by arithmetic. Physical measurements across the five buyers total 12,800 replies, 72,800 input ticks and 218,400 settings on these repeated groups.

The 2,300 score histories and corresponding aggregate fields match buyer_results.json, including the earlier Coverage rows copied from writer_results.json. The old and new fields require care. For Coverage the field links counts directed matches irrespective of timing. For the five new buyers it counts only matches with the correct timing. Of 322 structural Coverage rows, 57 have a difference. The old fields correct_link, complete, perfect and same_capacity map to the new links, all_links, exact and capacities. The reader preserves the original schema checks and hashes the normalized four-field map separately. This difference does not affect the reported live first and tuned counts.

The receipt's focus arrays give hits, correctly timed links and completely correct timed wiring. Each stage is selection budget followed by fit budget. For instance at 16 the tuned Delayed buyer gets 1,436 Direct and 1,700 Transit hits out of 2,048, versus 1,783 and 1,754 on Entropy. Entropy recovers all 64 timed links in both cases at this step. These are descriptive measurements on the same 16 groups. No independent confirmation, process-isolation audit or causal attribution of learning follows.

From the evidence root use an empty DIRECTORY and supply the six writer checkpoints in TRAINING as in the writer replay.

    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    python -B -m runoff.buyer_data unpack "$DIRECTORY"
    python -B -m unittest runoff.review.test_buyer_deploy
    python -B -m runoff.review.buyer_deploy "$DIRECTORY" "$TRAINING" | cmp - runoff/review/buyer_deploy.json

Omitting TRAINING gives a reduced audit with weights=false. It accepts the recorded proposal scores and forecasts and skips the neural forwards and the alternative forecast multiplication. The full receipt requires the checkpoints.

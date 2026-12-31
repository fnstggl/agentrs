# One-step coverage and the effect of repeated edits

## What was reconstructed

The independent envelope calculation used all five schedules, eight groups, five cases and both fit deadlines. All 269,200 entries in the score vectors reproduced byte for byte after fitting ordinary heads. Deduplication before simulation left 116,800 distinct programs summed within these banks, counting an unchanged graph in each. The four entries in each coverage mean are the anchor, best wire-only, best temporal-only and best coupled scores. Each comparison includes the anchor. These scores use the true held responses for retrospective diagnosis. Selecting those maxima is unavailable to a paid solver.

The coupled Plain ceiling at 16 is .891914 for Fade and .834893 for Trail. At 32 there is a small exception to the initial description of the Active ceiling. Coupled Fade reaches .98632544 from .98628267, a gain of .00428 percentage points. Trail remains at .98808118. Temporal edits alone reach .98893898 and .99163160.

The C++ reader rederived each candidate index from the random stream, decoded its relative move, updated the changed orders and tested the acceptance probability. It compared complete digests, trials, best endpoints and the accepted prefix of every winner. A second Python path reapplied the accepted operations. Both speed changes and all three older-site changes are relative to the current state. The proposal scores stay fixed at their initial values. The common random numbers give matched move types and preference switches. Uniform exploration agrees on the action index even across methods.

Across 160 dynamic prefixes and six variants including identity, 18,432,000 steps, 18,443,520 search evaluations and 177,204,022 order simulations reproduced. This includes rejected steps. The 240 static prefixes perform no walk. The readback checked feature and proposal charges separately from search evaluations, checked that packaged costs cover the starting cost, and recomputed eligibility for all 3,600 grades. No recorded miss occurred. The largest recorded fit plus refit was 1.181 CPU seconds or less and peak memory was 108,532 KiB. Historical clocks and individual fee components aggregated before recording cannot be authenticated.

## Distinguishing proposal value from cooling

Average over the five schedules within each of the eight groups. At 16, Joint minus Uniform was −.0121 percentage points for Fade and +.1275 for Trail. Joint minus the original anchor was −.0017 and +.0153 points. The likelihood-only and marginal controls also outperformed Joint in some comparisons. The average across five buyers does not produce 40 independent groups. These results give no strong evidence that learned proposal credit drove the improvement over the earlier one-step editor.

There is an important numerical caveat. Winner selection compares incrementally updated floating-point loss strictly. A return to a different graph with **identical integer predictions on all paid commands** can change the accumulated inner product in the last few bits. With the replay arm excluded, 92 of 800 dynamic releases changed the graph. Only 39 reduced the independently recomputed objective by more than 10^−7. The other 53 retained exactly the same paid predictions, calibration and mathematical loss. All 53 changed held forecasts, improving 21 and worsening 32. The maximum discrepancy between recorded and freshly evaluated winning losses was 1.39×10^−10 or less. Joint alone changed 18 graphs, with eleven such ties.

The separate tie sensitivity keeps the anchor whenever all paid sums match exactly. It leaves recorded outcomes untouched. Each pair in walk_ties.json gives the original difference from the anchor and the tie-preserving difference, in percentage points at the graph's own deadline. All fresh-32 differences vanish under this check. Replaying a deterministic trace therefore establishes reproducibility but does not imply that a changed graph improved its paid objective.

## Scope and commands

The checks reuse independent read_world, read_tape, read_machine, read_pairs and read_deploy logic in this directory. The established Reheat anchors and practice checkpoint states are inputs. The reader links the states to practice receipts, solves the regularized equations and checks the preference hashes. This is independent of the production walk and judge. It does not retrain the upstream learner or rerun Reheat. The comparative one-step grades in walk_effect are drawn from the earlier audited receipts. The walk grades use the independent D01 interpreter. No other competitor was evaluated here.

From the evidence root, after reconstructing the public training checkpoints under work/.cache/afterglow/training, run with numerical libraries set to one thread and Python assertions enabled.

    d=$(mktemp -d)
    export AFTERGLOW_PROOF="$d/proof.so"
    g++ -std=c++17 -O3 -march=native -ffp-contract=off -fPIC -shared afterglow/review/walk_proof.cpp -o "$AFTERGLOW_PROOF"
    python -B -m unittest afterglow.review.test_walk_proof
    python -B -m afterglow.review.check_reach
    python -B -m afterglow.review.check_walk
    python -B -m afterglow.review.walk_effect
    python -B -m afterglow.review.walk_ties

The checks took about 14.9, 46.4, 14.8 and 1.7 CPU seconds respectively on the review host. Exact hashes use little-endian arrays and the recorded numerical runtime. Floating-point or BLAS differences can change these commitments. Tests exercise relative operations, board arithmetic, damaged traces and altered replies.

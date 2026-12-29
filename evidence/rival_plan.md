# Can an investigator learn to challenge its current program?

The [previous attempt](suspect.md) could lose most of its advantage by paying for one misleading measurement. Try a different policy at the final decision. Generate the current medoid's 17 single edits: eight delays, three internal operations and six input swaps. Fit each and the current program to the same 11 observations. Predict each remaining offer. Learn to rank questions by whether they helped find a better computation on prior investigations.

## Practice

Use the 128 primary histories from suspect_0 through suspect_31, with the three actual purchases of the full method. For each of the 21 remaining offers recover the local winner on 12 from the 18 alternatives. Reward its reduction in log squared error with a .002 floor against retaining the current local prediction, evaluated on the other 20 revealed offers. No grading answers or hidden trees. The local winner uses maximum integrated likelihood, whereas the live decision searches all 46,656 trees and uses a medoid. This mismatch could defeat transfer. The [pilot](rival_pilot.jsonl) checks baseline reproduction in the three previously identified failures. It is in sample.

[Policy learning](rivals.cjs) fits ridge regression to 15 centered features of the disagreements within a state and centered clipped gains. Blind uses the original eight-row state with only the paid IDs exposed by the remaining mask. Cross cyclically misassigns rewards by ten offers. Early uses the first 16 histories. Fixed uses only the risk-weighted bounded disagreement of local alternatives, without training. A second predictor trained without centering may reject the learned question if its estimated gain is nonpositive. It still pays for the first three.

Run node evidence/rivals.cjs on indices 0 through 127 in order, then node evidence/rival_fit.cjs with the resulting JSONL path. Use the [locked weights](rival_policy.json). No re-training on the fresh panel.

## Fresh test

192 paired histories 107000–107191, even arc and odd corner. Shared eight rows and three adaptive purchases per recipient using the full posterior. Before seeing a fourth response, freeze each proposed question or stop. The submitted graph is selected from the global search updated with the real purchased label, then refitted afresh on 12 and unchanged on common 32. Stopping retains the 11-row graph, refit on 11 and on common 32. Share equal decisions exactly. Include every rejected model and branch. Record executed alternatives and purchase forecasts. Lower MSE is better.

For learned credit require lower loss than the old full buyer, predictive variance, fixed local alternative, crossed rewards, trained blind and early practice, at both refits. Pair by history and resample 10,000 times within shapes with seed 107220. Each contrast requires positive 95% lower bound, both shape means positive and mean positive after removing best history. Exploratory secondary comparisons cover stopping, fixed local versus old buyer and counts below .01. No multiplicity correction or wall-clock claim. If no clear advantage, end this local acquisition line. Investigate actual learning across histories beyond last-action selection.

Run node evidence/rival_panel.cjs for consecutive groups of six IDs, saving evidence/rival_0.jsonl through evidence/rival_31.jsonl. Run node evidence/rival_read.cjs.

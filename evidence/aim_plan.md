# Does a more precise belief help choose better experiments?

The previous shortlist gain came almost entirely from better decision boundaries. Move that computation into the repeated choice of four measurements. A new challenge changes the actual boundary from linear to curved, leaving the learner's hypothesis language unchanged.

Use 24 fresh independent histories 92400 through 92423 with the practice procedure of prior.cjs. For each pair, draw one four-leaf program using the split operation at least once. Test it on an aligned shift and on a nonlinear deformation of that shift, paired by graph, initial inputs, purchase noise, passive continuation, output scaling and query inputs. The deformation adds ±.38 times the squared tangential coordinate minus its centering constant inside the parentheses. The sign varies by history. The learner never observes this tag or the deformation parameters. The grading queries are separate from all candidate and planning points. Pilot 90111 checked acquisition, timing and deployment only.

All arms use the standard focus shortlist for exports. Each starts with eight labels, pays for four conditional experiments from 96 fresh proposals per step, then receives the same 20 passive examples. The anchors are an independent 96-input sample shared by all policies. At each step draw 64 graph and operation hypotheses. Record forecasts before buying. Compare:

* Project. Maximize mean squared covariance between the candidate prediction and predictions on anchors divided by candidate variance plus .001. This is an approximate predicted reduction in squared error under a linear update.
* Variance. Maximize current fine prediction variance.
* Coarse. Maximize coarse variance. All arms still compute both beliefs.
* Random. Take the first proposal.
* Masked. Use projected choice with each observed reply replaced by its own forecast for subsequent decisions only. Return the actual labels for the final inference and grade. This cuts feedback to buying without corrupting the final fit.

Lock the primary comparison on curved 12-label mean squared loss. Require positive lower bounds over variance, coarse, random and masked, with positive means dropping the best history. Use 10,000 paired 24-history resamples, seed 61743 and two-sided 95% percentile intervals. Report absolute errors at eight, twelve and 32, history-level harms, action changes and failure cases in both conditions. Include frozen eight-label programs refitted on the purchased 12. If the primary fails do not promote this buyer. Inspect whether any harm is specific to misspecification before scaling the search. Fit counts are matched, elapsed time and distinct evaluations can vary. No general efficiency, invention or recursive improvement claim.

Run `node evidence/aim.cjs {92400..92423}` with Node 24.24.0. Keep all arms and problems.

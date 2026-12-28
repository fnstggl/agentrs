# Finding A | Does practice teach a better learning rule?

**Partial success.** A different predictor cut mean squared error by about 30% on both challenges at matched label counts. Most of the improvement is available from a strong fixed nonlinear estimator. Whether more practice *keeps* helping depends on what the earlier problems have in common with later ones. Both tasks benefit when the mixer can read later observations. The change in that benefit with practice has opposite signs on the two laws.

Everything here is a development experiment on the mathematical benchmark. The original code, old results, and other research branches are unchanged. No externally trained weights or teacher were used. The new learners are human-designed statistical algorithms with fitted parameters.

![Two families, three sources of practice and the effect of revealing later observations](learning.svg)

## 1. What failed in the first study?

[Original implementation](../science.py) · [Study](../study.py) · [Replay and five training interventions](forensics/README.md)

Each problem draws 80 standard Gaussian inputs of dimension 4 through 11. With three fresh random directions, a, b and c denote the projections divided by the square root of dimension. Practice responses are tanh(2a)+0.3b, ab+0.5c, and a²+b+0.2c. Switching chooses b or c by the sign of a. Wave is sin(2a)+cos(b+c). Independent response noise has standard deviation .05. Those two test laws were visible to the investigators. New random draws are meaningful tests of these laws, with no claim to an independent family holdout.

### The original estimator

Let Z contain the n observed rows. Inputs were standardized across all 80 rows, including unlabeled query covariates. With zero prior, define

$$
h(x)=x^T(Z^TZ+2I)^{-1}Z^T,\quad
s=\max(\operatorname{sd}(y),10^{-4}),\quad r_i=(y_i-\bar y)/s.
$$

$$
f_i(x)=(x^Tz_i/d,\|x\|^2/d,\|z_i\|^2/d,h_i(x),r_i,1)^T.
$$

$$
\hat y(x)=\bar y+s h(x) r+\frac{s}{n}\sum_i v^T\tanh(W^Tf_i(x)).
$$

Only W (6 by 24) and v (24) are learned. Initial v is zero, so the baseline is ridge with a support-mean offset. The W gradient is zero on the first update, as expected. Each prior task supplies one Adam update at learning rate .01. Draw n uniformly from 8 through 31 and minimize mean squared query error over 24 disjoint rows divided by twice max(s,.25)². At 32 observations the reported metric is unnormalized error and the model is just past its training range. The correction sees the input geometry through h. After centering and scaling it processes each label separately before taking the mean. Re-evaluating this function with extra observations is the entire within-task update.

The experiment selector minimizes predicted response minus .28 times a design-based standard deviation. It favors low outputs. Global prediction accuracy can suffer even if it finds good minima. The old table combines two changes. Replaying all 20 checkpoints and crossing which model chose and read the observations gives the following exact decomposition at 2,048 prior tasks. Positive changes raise error.

| At 32 observations | Old zero-practice MSE | Change from settings with ridge | Change from correction on those settings | Final MSE |
|---|---:|---:|---:|---:|
| Switching | .95907 | −.03472 | +.00382 | .92817 |
| Wave | .96989 | −.01602 | +.03851 | .99238 |

The correction also hurts on ridge's original settings. The small panel contains 16 recipients per family shared by four seeds. On exactly the selected observations at 2,048, the new broad moment estimator gives .61139 and .78219. A fixed Bayesian mixture gives .66774 and .77162. These are retrospective substitutions on the same labels. They say nothing about improved decision making.

### The concrete shortcut

Put t = ‖x‖²/d before standardization. The three raw projections conditional on x are independent Gaussian variables with variance t. The expected bend response is t. Switching averages to zero. For wave, the sine averages to zero while the cosine averages to exp(−t) because its argument has variance 2t. A larger radius predicts *opposite* changes on bend and wave. This describes marginal expectations before seeing evidence.

The network had an easy route from squared radius to a positive correction without consulting the labels individually. Project its centered correction onto centered standardized radius within each task. At 512 prior problems this explains about 97% of the centered correction energy on both held-out families. At 2,048 it explains about 60%. This fraction concerns the neural correction alone. On fresh wave examples at 2,048 the radial component added .0414 MSE. The remaining nonconstant component saved .0248.

I tested the causal story. Removing t−1 from practice bend responses reduced the slope, helped both transfer laws, and lost nearly all the gain on bend. This intervention also changes variance. Averaging gradients on y and −y at the same weights helps more. Write the correction as its even and odd parts under label reversal. For ridge error e the paired loss numerator becomes

$$
\tfrac12[(e+c_{odd}+c_{even})^2+(-e-c_{odd}+c_{even})^2]=(e+c_{odd})^2+c_{even}^2.
$$

An evidence-independent radial bias can only add cost under this objective. On fresh random supports of size 8–31, the original, two ordinary passes, and paired losses give switching MSE .753/.749/.674 and wave 1.022/1.015/.879. The two-pass and paired arms both evaluated 4,096 gradients per seed. Pairing hurts saturation and reduces prediction amplitude on independent noise. Some benefit is shrinkage. The normalized original loss on fresh practice problems fell from .6055 to .5869. Finite differences across 168 weights on both sides of the scale floor agreed within 8.2e−12. The implementation learned something useful for its training distribution.

### Why this can persist even with perfect optimization

Let H denote observations and a query, and let m be the conditional mean of its outcome. On the target distribution, expected squared error equals irreducible conditional variance plus the expected square of the difference between the estimator and the target m. Training drives the estimator toward the *practice* m. Even perfect convergence can increase the second term when those conditional means differ. Moreover the original loss reweights each problem by its observation variance. A changing set of observations further changes the distribution of H. Higher capacity by itself does not fix those mismatches.

## 2. Alternative learners on unchanged test problems

[Moment estimator](moments.py) · [Comparative test](benchmark.py) · [Matched original settings](replay_panel.py) · [Overconfidence test](mismatch.py)

Use fixed, identical prefixes so the measurement isolates prediction. Sixteen independent training streams each get 64 fresh recipients per family, or 1,024 per family. Score 16 untouched questions per recipient. Compare methods within each stream. Early and late measures on the same problems are paired. These averages differ from the small active panel above.

| Model | Switching 8 | Switching 32 | Wave 8 | Wave 32 | Switching 32, larger inputs | Wave 32, larger inputs |
|---|---:|---:|---:|---:|---:|---:|
| Zero output | .990 | .990 | 1.030 | 1.030 | 2.225 | .994 |
| Ridge | .932 | .614 | 1.130 | .917 | 1.348 | 1.551 |
| Original 2,048 | .947 | .609 | 1.172 | .947 | 1.386 | 1.710 |
| Sign paired 2,048 | .889 | .547 | 1.018 | .839 | 1.220 | 1.411 |
| Fixed single mixed kernel | .735 | .417 | .994 | .942 | 1.094 | 2.516 |
| Fixed nine-model mixture | .734 | .438 | .863 | .637 | 1.179 | .931 |
| Learned, three groups 2,048 | .764 | .477 | 1.135 | 1.081 | 1.486 | 3.406 |
| Learned, broad 2,048 | .740 | .425 | .855 | .664 | 1.084 | .975 |
| Learned, broad 8,192 | .733 | .428 | .857 | .658 | 1.119 | .960 |
| Known family, best affine predictor | .694 | .377 | .743 | .589 | .845 | .813 |

Multiply only query coordinates by 1.5 for the last two columns. Keep latent coefficients, support, and measurement noise fixed. This is a radial distribution shift. Gaussian training inputs have unbounded support. The original model uses all unlabeled X to standardize and therefore also changes its normalization under this shift. New models use raw X. Running the fixed nine-model method with the old standardization gives .441/.639 at 32 on ordinary inputs, close to raw. The privileged comparison uses exact family moments. It bounds affine prediction for fixed samples, with no such bound on nonlinear learners.

### How the replacement works

Learn the relationships between pairs of observations across practice problems. For each practice group estimate a positive semidefinite kernel as a nonnegative sum of 14 supplied basis functions (polynomial, angular, radial and even/odd stationary kernels). Fit the off-diagonal response products by ridge-regularized least squares. Fit the remaining diagonal energy with a nonnegative noise term. These are uncentered second moments. Practice group labels are supplied. Family identity at test time stays hidden.

For each head j let C be the support Gram matrix with noise added. Predict with

$$
p_j(x)=K_j(x,Z) C_j^{-1}y,\qquad
\ell_j=-\tfrac12\log|C_j|-(1+n/2)\log(1+y^TC_j^{-1}y/2).
$$

Average predictions with softmax weights on these scores. They correspond to a Gaussian working model with an inverse-gamma(1,1) scale prior. This is an approximation for the actual functions. A new observation can change the influence of every preceding observation through both the inverse and the relative model scores. There is no pretrained model.

Three groups use the old practice families. The ten-group version also sees maxima, multiplicative saturation, higher products, independent noise and random piecewise linear functions at three resolutions. The noise control becomes familiar in this arm. The algorithm uses all practice labels for moments, including the original supervised query budget. At 2,048, methods average 89,120 labels per seed. Broad training costs about 1.48 CPU seconds per seed versus .92 for the original on this machine. The new result is a label-matched comparison with changed practice content and inductive bias. It cannot establish a total-compute gain.

| Previous tasks | Three groups, switch | Broad, switch | Three groups, wave | Broad, wave |
|---:|---:|---:|---:|---:|
| 32 | .4991 | .4586 | .8433 | .6986 |
| 128 | .4724 | .4466 | .8991 | .6834 |
| 512 | .4778 | .4241 | .9709 | .6737 |
| 2,048 | .4768 | .4249 | 1.0808 | .6643 |
| 8,192 | .5682 | .4277 | 1.3538 | .6584 |

The broad 32→8,192 gain is .0309 [.0176,.0443] on switching and .0402 [.0205,.0600] on wave. Subtracting the gain already present at eight examples leaves .0166 [.0037,.0294] and .0325 [.0167,.0484]. Switching stalls after 512. The fixed mixture still wins wave by .0217 at 8,192. At the .8 target on the tested grid, both broad and fixed reach it at 8/16 labels on switching/wave. The original needs 16 and fails by 64, respectively.

A separate diagnostic keeps every prediction head intact but recomputes its mixture weight after rotating the labels by one row. MSE rises from .428/.658 to .776/.727 at 32. Uniform mixing gives .452/.749. This test deliberately corrupts evidence. The trained access control below is stronger.

The narrow bank becomes very confident. Its mean joint-group noise fraction falls from .168 to .009. In a post hoc test give each head five alternatives for how much variation to leave unexplained. Narrow 8,192 wave MSE falls from 1.354 to .848. A fixed 35% unexplained term also gives .843. Ordinary shrinkage explains much of this recovery. Neither restores a positive wave learning curve. Under the true test law, previously unknown structure can be systematic. Modeling it as independent noise only mitigates the damage.

## 3. Does relevant experience teach better use of the next observation?

[Calibration](calibrate.py) · [Experience comparison](repeat.py) · [Replay control](replay_control.py) · [Removing later evidence from the mixer](gate.py)

An initial [130-weight gated ensemble](alt/stack.py) trained on the old three families deteriorated from .510/.834 at 32 prior tasks to .547/1.030 at 2,048 on a 128-case development panel. Adding more kernel choices left the basic failure intact. An additional small pilot trained on random spline networks also failed to establish a gain over fixed inference.

The next experiment holds the **same** architecture, optimizer, support counts, label counts, and evaluation tasks fixed while varying practice. The investigator knows the two test equations. This is a deliberate intervention on task similarity.

* Original uses the original three formulas.
* Related uses smooth multiplicative modulation and triangular oscillations. These were constructed with knowledge of the targets. They are close relatives. For independent Gaussian projections b and c, switching can be rewritten in distribution as (B + sign(a) C)/√2 after rotating b and c. One practice relative uses tanh instead of the sign. This is intentionally a strong prior.
* Recurring uses the exact two laws with fresh parameters. It measures what happens if the same kinds of problems recur. Neither related nor recurring is evidence of general far transfer.

### Estimator and results

Thirteen nonzero kernel regressors give vector p at each question. A fourteenth predicts zero. Construct a 30-dimensional g from an intercept, 13 normalized log scores relative to zero, 13 relative to the best score, the log sample-count/dimension ratio and two response statistics. The direct estimator predicts gᵀWp. With φ the flattened outer product of g and p, accumulate across practice tasks

$$
A=39I+\sum_t\Phi_t^T\Phi_t/24,\qquad b=\sum_t\Phi_t^Ty_t^{query}/24,\qquad \operatorname{vec}(W)=A^{-1}b.
$$

The flattening uses row-major order. Every query is disjoint from the support used to form g and p. The 390 coefficients are determined by a convex solve. The predictor is sign-equivariant. Conditional weights can be signed. At evaluation the receiver gets no law label. The same features also fit a residual variant around a Bayesian mixture of the 14 models. These are supplied components. The system learned a weighting rule.

On each row below, 16 fresh streams have 96 recipients per family each, for 1,536 recipients per family. All entries are MSE at 32 observations, paired across every column within a family.

| Prior problems | Original switch | Related switch | Recurring switch | Original wave | Related wave | Recurring wave |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | .4748 | .4388 | .4366 | .9378 | .6874 | .6527 |
| 128 | .4873 | .4312 | .4295 | 1.0004 | .6477 | .6168 |
| 512 | .5061 | .4269 | .4238 | 1.0560 | .6238 | .6007 |
| 2,048 | .5206 | .4249 | .4194 | 1.1080 | .6090 | .5927 |
| 8,192 | .5333 | .4232 | .4166 | 1.1688 | .6020 | .5878 |

The untrained 14-model evidence mixture scores .4326 and .6095. The related learner improves on that by .00934 [.00531,.01337] and .00747 [.00419,.01074]. All six planned adjacent gains from 128 onward are positive with at least 13 of 16 stream wins. The largest one-sided exact sign p is .01064. The last fourfold increase buys .00165 and .00695. At 64 target observations, the related learner loses on wave (.4850 versus .4785). The residual version at 8,192 gives .4265/.5985 but fails the full consecutive sign criterion on switch. The sign tests concern the probability of a positive paired stream difference. The intervals describe the means.

Repeating each early task enough times to reach 8,192 total terms in the objective controls the penalty per observation. This is exact reweighting of sufficient statistics, with no extra observations or simulated optimization cost. For 32,128,512,2048,8192 unique related tasks, this gives .6179/.4617/.4317/.4255/.4232 on switching and .9477/.6630/.6179/.6045/.6020 on wave. Duplicating a small set makes the fit particularly fragile. Even at 2,048 unique tasks, replay loses to 8,192 unique by .00232 and .00248.

### Direct test of later evidence

Use 16 additional training streams with 96 fresh problems per family per stream. Train on related tasks. At evaluation, every underlying regressor receives the full 32 labels. Restrict the **mixer** only. Refit the restricted variants from scratch, or intervene on the fully trained one at test time. The mixer always knows n/d.

| At 8,192 prior tasks, 32 observations | Switching | Wave |
|---|---:|---:|
| Trained mixer with no response features | .4380 | .6541 |
| Mixer trained to use first eight responses | .4242 | .6406 |
| Full fit, then restrict response features to first eight | .4427 | .6518 |
| Fixed 14-model evidence mixture | .4181 | .6122 |
| Full learned mixer | .4081 | .6021 |

Giving the mixer later labels saves .0161 [.0116,.0206] and .0385 [.0314,.0455] versus training with first eight only. The stricter question is whether practice increases *this benefit*. With 32 previous investigations it was .0456 and .0099. Moving to 8,192 changes the benefit by **−.0295** [−.0407,−.0183] on switching and **+.0285** [.0151,.0419] on wave. In switching, both versions improved and the restricted version caught up faster. The full method's lead over the fixed mixture from 8 to 32 target labels changes by .0012 [−.0052,.0076] and −.0176 [−.0220,−.0132]. The learned model has a better early wave prediction and the fixed method closes some of the gap. This distinction prevents reading a lower endpoint as universal acceleration.

## 4. A mechanism that gives large, sustained gains under a specific assumption

[Estimator](representation.py) · [Study driver](run_span.py) · [Label control](scramble.py)

This is a **changed benchmark**. Use the same original functions conditional on dimension eight. Mix eight coordinates with 56 independent Gaussian distractors through a common unknown orthogonal transform. The relevant rank is supplied. Every problem still has independent coefficients. The practice laws stay saturation, product, and bend. The learner gets no true axes or family labels.

Split each practice problem's 32 labeled examples into two independent halves. Compute two unbiased sample cross-covariances u and v between inputs and outcomes. Average (uvᵀ+vuᵀ)/2 across problems and keep the leading eight eigenvectors. Condition the same fixed nine-model predictor on those projected coordinates.

For task θ and true axes U, the conditional population cross-covariance has the form Uβ(θ). Independence of halves gives the conditional expected outer product UββᵀUᵀ. Averaging over isotropic task directions gives a positive scalar times UUᵀ. The linear parts alone ensure nonzero signal. In the original input space that expectation is proportional to the identity. There is no special orientation for this estimator to find there.

| Previous investigations | Fraction of true span recovered | Switching at 32 | Wave at 32 |
|---:|---:|---:|---:|
| Zero, raw 64 inputs | N/A | .8753 | .8719 |
| 32 | .299 | .9742 | .9203 |
| 128 | .402 | .9349 | .9096 |
| 512 | .616 | .8362 | .8636 |
| 2,048 | .882 | .6461 | .7645 |
| 8,192 | .968 | .5339 | .7070 |
| True axes supplied | 1 | .4815 | .6810 |

Overlap is the mean squared cosine of the principal angles. At low counts the direct estimate hurts. A secondary blend that trusts a projection in proportion to agreement between disjoint training halves gives switch .875/.871/.857/.803/.637/.530 and wave .872/.864/.859/.834/.756/.705 including the zero-practice raw baseline. These are mean curves, with no assumption that every early step is reliable.

All six direct late gains passed the sign rule, 15 or 16 stream wins each. At 8,192, reducing error relative to all 64 raw inputs saved .3414 [.3209,.3619] and .1648 [.1483,.1814]. The additional advantage after subtracting the eight-label lead is .1810 [.1609,.2011] and .1484 [.1302,.1666]. The first tested budget below .8 MSE shifts from 64 to 16 on switch and from above 64 to 24 on wave. Practice cost 262,144 labels per endpoint. There is no conclusion about net lifetime cost.

Changing the orientation independently for each test case erases the advantage (1.015/.948). Permuting labels within each half of every practice problem drops overlap from .968 to .124, close to chance .125, and raises errors to 1.010/.945. These controls tie the gain to learned shared structure.

## 5. Limits and the next experiment within Finding A

The two recurring difficulties are **relevance** and **revision**. Practice must identify something that carries over. A new problem must supply a way to reject that knowledge. Large gains under a common subspace show one identifiable mechanism. The original independently oriented functions share other structure, but learning their directions across tasks is futile. A finite kernel dictionary cannot represent arbitrary new mechanisms.

The next experiment should hide the degree of shared structure. Sample domains with a persistent, partially rotating, or entirely new representation. Train a decision rule on practice-only sequences to predict the difference in loss between transferred and fresh models *before* seeing the next labels. Update from observed predictive errors. Include always-transfer, always-reset, evidence-based model averaging, a trained rule restricted to the first eight labels and a rule given the correct regime. Keep base regressors and observations identical. On a fresh independent generator ask whether later evidence improves the transfer decision enough to beat the best fixed adaptive rule, whether this margin grows with prior investigations, and whether gains pay for practice. This remains untested.

## Methods, related work and reproduction

[Development protocol](PLAN.md) · [Reproduction](RUN.md) · [Original and span results](curves_evidence.json) · [Calibration and restricted-access results](calibration_evidence.json) · [Forensic and pilot results](diagnostics_evidence.json)

All comparisons are exploratory. Local plans preceded the indicated large runs and were published afterward. No external preregistration, untouched family confirmation or automated scientific discovery is claimed. Each independent stream has new practice data and new test problems. Intervals are descriptive paired 95% t intervals over 16 stream means. Tests on multiple proposed learners are exploratory. For a joint claim about all specified late increments, each component must pass. No untested intermediate checkpoint is inferred. The original four-seed panel has different dependence, detailed in the forensic report.

* [Conditional Neural Processes](https://proceedings.mlr.press/v80/garnelo18a.html) and [Attentive Neural Processes](https://arxiv.org/abs/1901.05761) motivate asking what aggregation retains. The original correction already has query-dependent inputs. Its ridge term also couples all input locations.
* [Super Learner](https://pubmed.ncbi.nlm.nih.gov/17910531/) motivates strong ensemble controls. Our regression fits separate episode queries and is distinct from the paper's cross-validation algorithm.
* [Bayesian Meta-Learning for the Few-Shot Setting via Deep Kernels](https://arxiv.org/abs/1910.05199) and [prior-data fitted networks](https://arxiv.org/abs/2112.10510) motivate learning a prior and checking it under changes to the task distribution. Our code estimates moments and solves explicit regression problems.
* [Task diversity in in-context learning](https://arxiv.org/abs/2306.15063) and [out-of-distribution generalization](https://proceedings.mlr.press/v267/goddard25a.html) motivate separating draws from task support. Their results do not directly apply to this estimator.
* [Provable Meta-Learning of Linear Representations](https://proceedings.mlr.press/v139/tripuraneni21a.html) provides a precedent for estimating a shared subspace. The conditional argument above concerns our Gaussian generator and independent half-samples.

# R8 — failed / discarded ideas (what each taught)

- (engineering) An ad-hoc scan of the official CIFAR / MNIST test sets for duplicates outside a family generator was
  refused by the permission layer. Lesson: the rule "test sets only inside generators, for sealed seeds" is enforced;
  generators now drop test rows duplicating train / validation images at generation time and count them in
  `protocol["dropped_eval_rows"]`, which needs no separate scan.
- (engineering) Exact expected-Fisher EWC on 100 classes costs 100 backward passes per sample (per-sample Jacobian
  of all logits); replaced for the image families by the unbiased one-sample Monte-Carlo estimate of the same
  quantity (`fisher_mode="sampled"`).
- (engineering) BatchNorm as the default CNN normalisation: incompatible with the per-sample functional calls of
  EWC (vmap) / MIR and its running statistics follow the latest task; GroupNorm with a fixed group size is the default.
- (calibration) EWC on E-B13 with lam = 100 (the clr.neural default) and SGD lr 0.03 / momentum 0.9 tracked fine-tune
  (0.039 / 0.029 mean accuracy at rows 17 / 18) and then diverged (NaN logits -> the sampled-Fisher multinomial failed
  at the 20th boundary; cell b13_ewc s0, 303 s; kept in runs/calib_failed_b13_ewc__s0_diverged). The accumulated
  penalty step lr x lam x sum F_j exceeds the stability limit for the largest Fisher entries. Lesson: EWC's lam must be tuned jointly
  with the learning rate on the image families (rerun at lam = 1: b13_ewc_l1).
- (calibration) The auto-lam RanPAC head at width 2,048 on E-B14 (1,000 boundaries) re-selects lam with an
  eigendecomposition of a 2,049^2 matrix at every boundary: ~2 h per cell. Aborted after 100 tasks; replaced by a
  width-1,000 head with the lam = n/1000 rule (23 min). Lesson: per-boundary model selection must be O(d^2) or
  amortised on 1,000-task streams.

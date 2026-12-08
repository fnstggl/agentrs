# SYN-MECH — proposed KB lines (format `kb/SCHEMA.md`; the coordinator merges)

## kb/claims.md

- [C-SYNMECH-1] Design claim: a mechanism-first world model (VMWM, `reviews/R3/SYN-MECH/DESIGN.md`) can route without
  any identification window. It uses a per-variable sticky-HMM forward filter over (version × reliability × drift).
  If that routing model is the true law of (regime path, history), the filter's MAP decision is the Bayes rule. With
  a plug-in model, its excess misrouting over the Bayes rule is ≤ 2·TV(true, model). — [THM-ours] DESIGN.md App. A.1
- [C-SYNMECH-2] Widened-null false-spawn bound, extending THEORY-R2 §7.3. A spawn statistic that compares a fresh
  version against a mixture null {filter, same-mean/re-estimated-variance, drift tracker}, with ε-contaminated and
  η ≤ 1 tempered likelihoods, satisfies P(spawn from u) ≤ e^{−(τ−ρ)} + P(sup Reg(null) ≥ ρ). Here
  Reg(null) ≤ min_c Reg(c) + log 3. Putting nuisance alternatives in the null, rather than raising τ, is what restores
  control under noise-scale changes and drift. — [THM-ours] DESIGN.md App. A.2
- [C-SYNMECH-3] Bounded influence: with a shared Cauchy outlier density q_out (wider scale) and ε-contamination, one
  observation changes any decision log-likelihood ratio by at most η·log(1 + (1−ε)·sup t/q / ε). At scale ratio 10 and
  ε = 0.01 this is ≈ 7.1 / 7.8 / 9.4 nats for hypothesis means 0 / 10 / 30 predictive sd from the outlier centre,
  growing as 2·log(distance) beyond, and → 0 for observations far from every hypothesis. — [THM-ours] DESIGN.md App. A.2(i)
- [C-SYNMECH-4] For an agent that intervenes only on its actions, the object a planner needs is
  P(o_{t+1} | H_t, a_t). Under sequential ignorability (actions depend only on the observable history and independent
  randomness), this conditional is policy-invariant on the common support. Markov truncations are not policy-invariant
  when hidden state carries information beyond the window. Structural state→state edges need do-data or invariance
  (ICP). — [THM-ours] DESIGN.md App. A.3
- [C-SYNMECH-5] Feasibility check (synthetic; not a benchmark family). It used R2-CAUSAL's X3 change-detection world
  with identical streams; the stream copy was verified by a bitwise FML identity rerun. VMWM's change core (no sleep,
  no merges) against X3 FML, seeds 0 (dev) | 1-4 (held out):
  - noise σ×3 for 1,000 steps: 1 version in 5/5 (FML 2 in 5/5);
  - drift over 500 steps: 2 versions in 5/5 (FML 4-6), drift NMSE 1.17-1.46× forgetting RLS (FML 1.4-4.4×);
  - drift over 2,000 steps: 1-2 versions (FML 3-6), 1.15-1.30× (FML 5.7-12.8×);
  - t₃ noise: 1 version in 5/5 (FML 2 in 1/5);
  - but abrupt changes are detected in 6-8 steps instead of 2;
  - a duplicate fragment appeared in 2/4 held-out abrupt runs, and 1 false drift episode with 30 switches on the dev
    seed of a misspecified null. — [EMP-ours] `reviews/R3/SYN-MECH/checks/cd_suite.{py,json,out}`, DESIGN.md §5.9
- [C-SYNMECH-6] X3's per-step cost J^2.6-3.4 and storage Θ(J^k F²) per version come from enumerating parent sets
  over all J variables. Screened candidate pools of size L give per-version storage Σ_{i≤k} C(L, i)·F² (young) or F²
  (compiled), independent of J. At J = 100, compiled templates need ≈ 7-50 MB against 15.9 GiB for X3 (formula,
  3 versions per variable). — [THM-ours arithmetic] DESIGN.md §3 (not measured; P-S-1 tests it)

## kb/open_questions.md

- [Q-SYNMECH-1] Do templates shared across variables (role-aligned cross-variable merges) arise without labels? Does
  zero-shot novel-slot transfer (E-B4 `novelslot`, E-B9 `novelslot`) follow, given an alignment anchor? Pre-registered
  as P-B4-3 / P-B9-3.
- [Q-SYNMECH-2] What does bounded influence cost in detection delay? The prototype detects an abrupt change in ≈ 7
  steps where X3 takes 2 (contamination caps the evidence per observation). Is there a tempering / contamination
  schedule that is robust under heavy tails and as fast as X3 on clean data?
- [Q-SYNMECH-3] Does a history-conditioned MLP + replay (B-MLP-H) match explicit versioning on E-B6 and E-B10 L4-L5
  at equal planning budgets? This is R2-ROUTE's refutation criterion, adopted as kill criterion 2 of DESIGN.md §8.
- [Q-SYNMECH-4] Does per-template feature growth with exact backfill reduce misspecification-driven fragmentation and
  false switches (P-CD-6, P-B8-1)? Or does the residual-bootstrap self-calibration of τ do all the work?
- [Q-SYNMECH-5] Does CAM's effect data (typed fields) have sparse in-degree and recurring mechanism versions
  (Q-X3-4)? This is the pre-registered gate for Stage C (DESIGN.md §7 C0).

## kb/disagreements.md

- [D-SYNMECH-1] X3 (§2.4): spawn when a fresh version beats the *active version* by τ_new. Versus SYN-MECH:
  reliability changes, drift and heavy tails all make the active version's sequential predictor lose log-loss, so
  raising τ cannot fix the T4 failures. The nuisance alternatives must enter the null (C-SYNMECH-2). Open; evidence in
  DESIGN.md §5.9.
- [D-SYNMECH-2] Directive §15 "Applicable context model" read as a separate classifier. Versus SYN-MECH: it should be
  an *emission* model per template (cue/code likelihood + input support), combined with the history filter by Bayes'
  rule. A separately trained router re-creates the boundary-trained task classifier that R2-ROUTE found in H3. Open.
- [D-SYNMECH-3] X3 / R2 usage: "causal mechanism" for evidence-selected parent sets. Versus SYN-MECH: for planning, the
  relevant notion is interventional validity with respect to the agent's own actions (C-SYNMECH-4), which needs no
  structural causal claims. Structural edges must carry identification labels (do-identified / invariance-supported
  / predictive-only). Open.

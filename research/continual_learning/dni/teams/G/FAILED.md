# Team G: failed ideas and what each taught

1. **The design's mean-token-log-prob decoder rule** (DEMO_DESIGN §3.5), on SmolLM2-360M with the oracle in context.
   - What happened: it picks long multi-token codes (escalate:new_payee_review, deny:account_standing) on almost
     every case. Once the first sub-word is chosen, the remaining tokens are near-certain, which inflates the mean.
   - What it taught: the shared decoder must be calibrated. Record mean, sum and content-free-calibrated (pmi)
     scores from the same pass, and fix the rule on calibration items of a different dev world before any
     comparison.
2. **≤ 1.7B non-reasoning readers for PolicyDesk** (G1).
   - What happened: with the true policy verbatim in context, pooled N2 ∪ N3 is 0.22-0.23 (SmolLM2-360M; blind
     0.17-0.19), 0.16-0.20 (Qwen3-0.6B) and 0.20-0.23 (Qwen3-1.7B). C1 is 0 for every reader. Predictions collapse
     onto one action per scoring rule (approve 141-162 / 180 under the sum rule).
   - What it taught: one-step rule application from context is missing below ~2B. Thinking restores it for single cases
     (Qwen3-0.6B 14 / 20 vs 0 / 20), at ~40× the CPU cost.
   - So the memory arms cannot be tested fairly without a reasoning or meta-trained reader. Run ids cf490cef8918,
     df6608ba8531, 172cd08d18c1.
3. **J's N2 / N3 forms as specified** (G3).
   - What happened: they are solvable by nearest-case copying (NN-copy 0.41-0.48 pooled, with oracle stream labels),
     and X3 by answering the lower bound (100 %).
   - What it taught: novelty must be checked against a copier, not only against template text.
4. **J's example C1 rendering** reused the stream's account-detail phrase. It violated J's own 8-token skeleton rule
   (60 / 60 C1, 60 / 60 C2, 50 / 50 X2 and 3 / 30 X1 items in the first build). It was fixed before any model was
   evaluated on the final views.
5. **Process bookkeeping.** `$!` after a backgrounded compound command returns the subshell's PID, not the wrapper's.
   My first kill left the wrapper alive, and it started a second heavy job. Both were found through /proc children
   of my own processes and stopped, and the partial output was deleted. Lesson: launch with `setsid` and have the
   wrapper print its own `$$`; record that.
6. **G2 as specified.** It passes vacuously: F is ~90 % `approve`, and the sum-rule readers answer `approve` almost
   always. What it taught: retention sets must not be passable by the majority class.
7. **LM-free frequency actor as the experience source.** It solved 65.6 % of cases, yet verified 0 / 344 hidden-rule
   cases. What it taught: outcome-only learning is bounded by label coverage, which the attempt policy sets. E-G1
   uses an exploring actor instead.
8. **J's R3 inducer** (depth-6 tree on token presence plus numbers named by the preceding word), executed directly
   ("H-direct").
   - On the frequency actor's records it found 8 leaves, because no hidden-rule label exists there.
   - On the exploring actor's records (`analysis/r3_tree_probe.py`): TA 0.43, TB 0.45, TC 0.62, X2 0.38, X4 0.46. Adding
     positional number slots (TC 0.75) or depth 16 (TA / TB 0.57-0.60) helps a little.
   - What it taught: with 101 verified hidden-rule cases, the symbolic hypothesis is a weak teacher (about 0.5 on
     N1). R3 needs its 6-configuration tuning budget. VHD's symbolic-teacher route is label-coverage-bound.

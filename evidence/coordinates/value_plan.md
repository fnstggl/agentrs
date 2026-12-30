# Last circuit panel. Value the answers that a graph can actually use

[First study](decision.md). The selected projection often disagreed with the answers its graph could safely transfer. In particular if all hypotheses assign probability one half to all unseen answers then disagreement among predictions is zero. The labels of two states mapped to the same unknown leaf are nevertheless identical. One probe can resolve both.

The new proposal uses signed labels. Let m be the posterior mean of future answers and C the expected outer product of the signed answers, including shared uncertainty from unseen leaves. For every possible query i and both replies r, predict the program selected after adding that reply and freshly fitting leaf votes. Let its signed predictions be g(i,r). For consistent supports with independent fair unknown leaf labels, the expected accuracy on uniformly drawn states is

    1/2 + sum over r in {-1,+1} of mean_j g(i,r)[j] (m[j] + r C[i,j]) / 4

This follows by writing the indicator of a signed answer as (1+r y_i)/2. On a misspecified family retain the least-conflicts fallback and treat value as a heuristic. The post-answer graph for each branch is committed before the reply. Test the formula against complete truth-table enumeration on an independent tiny case. No training labels beyond the cap. No access to host code or future responses by the buyer.

Use fresh histories 88201 through 88216, two openings, same code and past tasks as the first study. All arms get 8 initial examples, 8 paid choices, 16 passive examples. The new buyer maximizes the above quantity. Cut only the contribution to C from shared unseen leaves. The mixture uses a different hypothetical prediction for each future state instead of valuing one actual refitted graph. Keep the old variance rule, precommitted design, original quadratic kernel, batch restart, dependency removal, restoration and no-change, inverse and unrelated tasks. Report all. No further experiments on this proxy after this panel.

Primary mean across three-way parity, switch and majority on all 64 states at 16. Require positive paired 95% lower bounds against variance, cut and coverage, also at 32 for persistence. Compare with mixture separately. Report direction on endpoints unseen by all buyers through 32. Bootstrap whole histories 20,000 draws, seed 882. Include word counts and acquisition CPU. This is a mechanism test, not a cost-matched G2 pass. Strict restart and all prior gates stand.

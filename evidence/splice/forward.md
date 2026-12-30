# Forward induction control

The [implementation](forward.py) receives a positive alphabet size, the [paid interface](measurement.md) and unlabelled probe words. Its only source of labels is a callback. Terminal positions must be stable across calls. Neither a mechanism name nor a supplied table enters the fitter.

* `fit_model(a, ask, probes)` shares a purchased vector across all terminal models. Each distinct positive word is requested once.
* `fit_scalar_model(a, m, buy, probes)` uses the same algorithm for each terminal separately. Its caches share no information between terminals.
* `fit` and `fit_scalar` compose those inferred lists into one [signed table](../lab/polarity.py) with at most 256 delayed states and 16 fitted bits. The two model functions also permit the [alternative compiler](../lab/continuations.py) to use exactly the inferred components.

## What a measured contradiction buys

Each terminal has a discrimination tree. Leaves store access words. Internal nodes ask for the final response to an access word followed by a distinguishing nonempty suffix. The initial leaf is reset. Each leaf and event determine a paid immediate response and a successor leaf, found by querying the tree on the extended access word. All calibration here is internal to building a hypothesis.

For a mistaken paid word w of length n, let r(i) be the access representative reached in the current machine by the first i events. Define g(i) as the measured reply on r(i) followed by the last n−i events. Then g(0) is the paid truth and g(n−1) the model prediction. Bisect to find adjacent unequal values g(i), g(i+1). Monotonicity is unnecessary. The access word r(i) followed by the next event lands in the same old leaf as r(i+1). Their different replies to the remaining suffix now justify separating them. This adds one leaf with a genuine distinguishing witness. Earlier splits persist. All access words remain reachable because they are prefix closed and their own leaves retain them.

After each round the learner rebuilds the transitions, orders all measured words by length then lexicographically, and selects the first discrepancy per terminal. This includes incidental purchases made during construction or bisection. The vector version decides the discrepancies for the whole round before making the next splits. When all answers fit, it tests the two-event continuations of every access representative. All new answers reenter the same audit. A model returns only after there are no new purchases and no remaining measured contradictions.

## Additional active probes

A first implementation missed long cycles on the exposed artificial stress mechanisms. During development I added a generic repeated-event check using a separate stream of 128 smoke probes from seed 64731. This choice uses experience with those mechanisms. They cannot serve as independent evidence of generalization. No diagnostic panel outcomes or hidden transition tables enter query selection.

The learner pays for the public probes and singleton events. For alphabet size a, set d = min(16, floor(512/a³)). When d is positive, buy all two-event controls yz. Try x repeated k times before yz for k from 1 through d and x different from y. Stop the survey for each terminal at the first k changing a control. Keep the first such control per x. Compare the two responses to z alone and choose the starting prefix, empty or x repeated k times, on which y changes that answer. Extend the original x run up to 2d. Also put a run of up to d copies of x after the chosen prefix and y, then test z and yz. Every extra answer is paid. This finite check can miss a distinction requiring another pattern.

Each terminal has at most 64 leaves. For compiler input, an incoming edge becomes a state distinguished by the pair of emitted bit and successor leaf. A reset copy is reused when possible. More than 64 resulting states in any component raises a separate limit. The measurement driver enforces the experiment's stricter length, event and scalar budgets. Its exceptions propagate unchanged. The fitter also bounds internal cache size and input iteration in case of a faulty caller.

## A paid-fit failure

Take two binary-event instruments. One always returns zero. The other returns one only on 0101101. With supplied words 01 and 01101 both give identical answers on all 71 queries, including the adaptive checks. The returned machine misses 0101101. Adding that word to the supplied list repairs the miss but leaves a false positive on 10101101 despite agreement with all 129 paid answers. Termination certifies consistency with finite measurements. An all-word comparison requires an independent evaluator.

Run `python -m unittest splice.test_forward` from the evidence directory. Five tests cover all 2,080 unordered binary two-state responder pairs with repetition, the ambiguity above, permutation and complement checks, driver failures, and addressed smoke fixtures including scalar identification through size 15. Larger flat products can overflow even with exact component identification. The smoke comparisons use the development stream described above, with reference access confined to the test harness.

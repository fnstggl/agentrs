# Reading the contraction control

The pretest method is in [rival_plan.md](rival_plan.md). Build and test from the evidence directory.

```sh
g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared reserve/rival.cpp -o work/.cache/reserve_rival.so
python -B -m unittest reserve.test_rival
```

The inputs of `rival.solve(x,y)` and `rival.buy(x,y)` are only complete paid words and displayed replies. Each call starts fresh. The first idle bit gives the display direction. The optional environment variable `RESERVE_RIVAL` names another locally compiled library.

* Test the known modulo model directly. For singleton sets propagate equalities from the most restricted refusal, merging components forbidden to share if they were accepted together in a session. Colour the remaining classes using saturation degree. There are at most 20,000 recursive calls and 128 completed draws. Duplicates can occur. A public modulo fallback is explicitly flagged when a cap leaves the set empty.
* Eliminate physically impossible families by repeated admissions, rank and first-denial tests. Prefer an exact singleton explanation from eight words onward when available. This is a heuristic model selection rule. For low ranks the true mechanism can differ from a singleton explanation.
* For edges, weight final rank deficits by two and refusal gains by one. Discard gains at maximum observed rank. Every distinct subset contributes a signed rank term. In Reserve a proposed edge has gain one precisely when it spans different components. In Fill one edge has gain zero precisely when both endpoints are saturated. The second copy contributes a further unit precisely when the endpoints are in two distinct unsaturated components. Later copies never help. This permits a joint price table over 45 placements per deletion. The 23 occupied slots of other roles are blocked, leaving 22 legal choices including the current assignment.
* Use a deterministic annealing schedule with shuffles and heat-bath placement, swaps, partial bench exchanges and two-edge rewiring. Up to 20 paths per eligible edge family at 64 passes each for a fit, 9 at 44 for buying. Every third path can restart from an elite and skip the first third of the schedule. Verify the incremental objective against direct ranks at the end of each path. These budgets do not enumerate feasible sets.
* Retain up to 72 distinct encoded assignments in order of deficit then replay errors. The first one appears in `work['first']`. For the primary program choose a minimum-deficit point minimizing disagreement on 192 fixed synthetic words with the retained ensemble. Weights decrease exponentially with excess deficit. The known modulo fit, when exact, takes precedence. This is approximate predictive projection. Assignment encodings can represent equivalent predictions. Population counts and weights have no posterior interpretation.
* Buy a repeated-role and modulo probe first. Then evaluate 720 exploratory words and 460 local variants from a pool of up to 20 by joint response entropy, sum of per-position variances and exposure. Forecast probabilities in `work['p']` include the display flip. Log counts include agenda rescoring, full prefix replay and proxy work. The reported search `slots` count refers to legal slots. The raw table count is 45 times `coordinates`. Cap exhaustion in singleton enumeration appears in `caps`. The fixed edge path budget is always a bound, even if a perfect paid fit is reached.

Tests use independent direct rematching, including every omitted bench in Reserve, on invented devices with seeds starting at 920000009 and separate proxy words. Measured costs vary by CPU. Use the host's end-to-end meters, including program generation, for eligibility.

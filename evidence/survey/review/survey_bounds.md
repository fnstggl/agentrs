# Independent information checks for moving comparisons

From `evidence/` with one CPU thread and assertions enabled

```
python -m survey.review.survey_bounds > /tmp/survey_bounds.json
cmp /tmp/survey_bounds.json survey/review/survey_bounds.json
PYTHONPATH=work/.cache/survey-deps:. python -m unittest survey.review.test_survey_bounds
```

The demonstrations are invented and above budget. No development or reserved fields, goals, paid logs or learner results enter. Tests call the public meter only on invented environments. They check both commissioning words, signed returns, wraparound, wrong openings, illegal later stops and refusal beyond a small synthetic budget. The receipt is a mathematical and functional check without VM or timing claims.

## What survives comparison

The two stationary launches return the sign on all twelve steps. In every permitted model magnitudes are positive and commissioning agrees under the correct sign. Reversing it matches nothing, so refitting cannot change a frozen graph's output. A constant feature cannot exhibit both possible magnitudes on a field with a boundary. A first crossing followed by immediate reversal gives normalized (2,1) for Lag and (2,2) for Run. One step always agrees for these two sensors on the same field. Reversal is a moving command. Reserved stationary codes are confined to commissioning. A straight segment of length 12 ends at the antipode. Only 24 consecutive moves in one direction wrap a Run comparison back to its start.

Every first move measures an undirected neighbor difference. The connected lattice determines a binary field up to complementation from all those differences. A Key has different forward and reverse indications on an edge in its selected direction. Neither field mechanism can do this. Constant fields coincide with Flat, including the displayed reversal when applicable. These are all aliases. The additional comparator models Edge (previous site) and Start (launch) also differ on nonconstant fields. After crossing a boundary, continuing straight distinguishes Edge from Run and Start. Reversing distinguishes Lag from Edge and Run from Start. Lag and Start agree on the first two steps and separate on the third after any first crossing.

For a fixed mode place a signed constraint edge between each reference site and the new site. A contradiction around a cycle excludes that mode. Otherwise binary labels are fixed up to one independent flip per connected component. All references belong to the earlier path, so each path joins its visited sites into one component under every rule considered. The component partition is mode-independent even though the fitted parities differ. With h discretionary orders there are at least 576−12h components and at least 576−13h sites outside all active orders. Stationary visits convey no field information. At 16 and 32 the component counts are at least 408 and 216. Feasible fields modulo global complementation number 2^(components−1) per viable structural mode. This statement alone does not quantify accuracy.

## Exact worst-case prices

Use the ideal continuous filtered Gaussian law. Every sign pattern has positive probability. The separable 24-point circulant filter has normalized one-dimensional minimum eigenvalue about 0.0000397072. For an exact check, each unnormalized Fourier eigenvalue is a polynomial in exp(−2/9) with algebraic coefficients and constant term one. It cannot vanish, by transcendence of the exponential at a nonzero algebraic argument. Thus the Gaussian covariance is nonsingular. This support statement does not treat a finite seeded generator as a distribution over all patterns.

After sign normalization, the registered rules have 2 × 2^575 − 1 + 4 = 2^576 + 3 different behaviors. Each discretionary order supplies at most twelve bits, also under feedback. At least 49 discretionary orders are necessary. With the two openings the exact adaptive price is **51 orders, 765 actions**. If both the mode and structural status are supplied, 48 discretionary orders suffice and are necessary.

For a constructive upper bound traverse 48 paths of twelve steps. Alternate horizontal and south moves. Move east except on row 23, where the horizontal move is west. Every 24 horizontal moves the row returns and the column shifts by −2. The twelve laps therefore visit every site exactly once before closure. Given a mode, the forward paths fix a field up to complement or yield a contradiction. Without a viable control, any two distinct remaining structural candidates have a one- or two-step separator, padded to twelve moves before asking. If a control fits, there are just five possible forward transcripts to check. The receipt exhausts all five. For the all-one transcript only Flat and north Key remain. For each other control transcript a two-step prefix separates all survivors, including both structural candidates. Thus one final order suffices. An adaptive choice occurs only after complete responses.

For fixed orders the exact price is **98 orders, 1,470 actions**. Both structural output spaces must individually have binary rank 575 and intersect only at zero. The concatenated measurement must therefore have at least 1,150 rows, requiring 96 discretionary orders. Achieve this by appending the reversals of all 48 paths. For the Lag field let p[j] denote the edge difference at move j of one path. Run on this all-turn path directly outputs edge differences of its own field. Equal readings in both traversals require p[j−1] = p[j+1], taking p[0] and p[13] as zero. Hence all twelve differences vanish. The checker independently verifies joint rank 1,150 and excludes every Key alias. These sharp prices concern the source family only. All-turn paths deliberately alias Run and Edge. For the expanded comparator set the checker uses the forward path then repeatedly separates two remaining hypotheses. At most four extra orders suffice because at most four field hypotheses and one Key survive, or just Flat and north Key.

## Prediction limits under stated priors

For an independent fair sign at every site, observed component phases remain independent fair bits conditional on paid evidence, assuming decisions depend only on that evidence and independent randomization. Even with known mode the best achievable conditional accuracy is one minus half the probability of crossing between components. The helper `uncovered` computes this probability exactly for any component labels. For a nonzero displacement the destination is uniform by translation invariance. At least the fraction outside all active orders lies in singleton components. Therefore the upper bounds under this **separate iid control** are

| Mode | 16 | 32 |
| --- | ---: | ---: |
| Lag | 0.70920 | 0.86272 |
| Run | 0.65805 | 0.83858 |

Values are rounded upward. These numbers do not constrain the smoothed Gaussian field.

For the public Gaussian source, normalize the circular autocorrelation of the one-dimensional filter to obtain r. Sites displaced by (x,y) have differing signs with probability arccos(r[x] r[y])/π. The movement mixture gives equal weight to straight-repeat probabilities 1/4 and 13/16, including accidental repetitions. Lag sees one step initially and thereafter a return, diagonal or two straight steps. For Run the displacement is the length of the trailing straight segment, a geometric law censored at the current time. The exact displacement mixture gives calibrated Flat expected accuracy 0.79087659 for Lag and 0.72792689 for Run. Even perfect prediction can gain only about 0.20912 and 0.27207 respectively in this population. Nonnegative correlation makes the default equal-class answer optimal given only the movement history and no field observations.

With a fully disclosed field and a wholly hidden independent fair choice of the two rules, their outputs disagree exactly when their reference sites differ in class. The references coincide on the first step. At later steps a trailing length s puts them |s−2| cells apart, including one cell on a turn. Integrating gives disagreement 0.17959804. The ideal mode-blind accuracy is 0.91020098. This calculation is prior to informative measurements. It is no bound on a procedure that learns the rule from replies.

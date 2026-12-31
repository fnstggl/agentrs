# Distinct functions and costs of interrogation

The [fixed probes](probes.json) are one list of 32 packed expressions. Their two compulsory openings are followed by 18 non-mean defaults receiving the same three writes with values 1, 2, 4. The remaining three defaults apply floor mean, so their common test uses 2, 4, 6 to distinguish the three single matches. The last nine questions test six disjoint triples covering keys 3 through 20, then three staggered triples with rotated weights. All discretionary questions begin at zero, clear the subtotal at the prescribed diagnostic rating after the writes, and request one default. The first 16 cost 16 resets and replies, 87 packed tokens, 73 ratings, 57 chosen keys including defaults, and 14 default invocations. The full fixed tape costs 32 resets and replies, 183 packed tokens, 153 ratings, 121 chosen keys including defaults, and 30 default invocations.

## Why the count concerns predictions

Fix the reply convention. For each writer and reader, submit a value of 2, break the line as prescribed and request the default. A linked pair and an unlinked pair give different ratings even with floor mean. Pad with any number of initial explicit zero submissions to reach any allowed goal length. The starting literal is irrelevant after the break. Repeating a linked write of 2 before that break gives default 2 under Last and 4 under Total. Those values still differ under every diagnostic operation.

Thus the set of supported goals distinguishes the update rule and the full reader by writer incidence matrix. Equal columns identify writers sharing a slot because every slot has readers, and equal rows identify readers sharing a slot because every slot has a writer. Slot names alone are immaterial. An arbitrary simultaneous renaming preserves every answer.

The number of onto writer lists is

\[
W=\sum_{j=0}^7(-1)^j{7\choose j}(7-j)^{21}=414847224363337920.
\]

There are \(R=21!/(3!)^7=182509367040000\) balanced reader lists. Each equivalence class has exactly \(7!\) members. This gives **15,022,520,701,756,680,706,513,920,000** functions per rule and fixed sign. The stipulated law is uniform over these equivalence classes conditional on the rule and sign.

## Query limits

Write \(F=WR/7!\). An adaptive tree with \(m\) more calls after the two common openings has at most \(7^m\) leaves. The fixed sign and openings give no information within the structural family. Since \(7^{33}<2F<7^{34}\), exact identification on every supported goal requires at least 36 total calls. This lower bound also permits unrestricted legal expressions. For the restricted tests with a single terminal recall and at most three explicit writes, Last can reveal at most one of four possibilities, namely no write or one of the supplied values. As \(4^{46}<F<4^{47}\), Last alone requires at least 49 total calls for guaranteed identification under that restriction. Conditioning on the buyer's randomness leaves these counting arguments unchanged.

At 32 purchases, the probability of exact functional recovery under equal structural weights and the stated prior is at most \(7^{30}/(2F)\). Under the restricted probes the corresponding probability conditional on Last is at most \(4^{30}/F\). These are exact-recovery limits. They do not bound accuracy on a finite set of grading queries, and a near-perfect predictive policy may never recover the entire matrix.

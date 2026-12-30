# A maker of operations learned from a life of full problems (troupe; written 01:46 UTC 2026-12-30, practice)

**Where this stands.** `maker.py` learns a kind from 1,024 small problems whose places and readouts are told. Here nothing is told: every stored problem has an operation of its own (never met again) at places not surely known, behind an unknown noisy readout,
in units of its own, and the life mixes several kinds that nobody marks. So this is not a proxy with supplied kinds or places (R000085, R000086).

**Limitation attacked.** V96: births from a covariance of earlier words gain little in full problems (own 16 words over a smooth bed +.027, +.022, +.007 at 64, 256, 1,024 rows), true relatives no better: the form is the limit.

**First result, by controlled replacement (one practice kind, 6 new full problems, places told, loss at 64 and 256 rows).** True operation .581, .419. Kind known exactly .587, .441. Maker taught by *known* operations: 16 of them .601, .474; 64 .630, .452; 256 .617, .452. A maker nobody
taught .674, .541. **Sixteen operations are nearly enough if they are known well.**

**Mechanism** (`src/swm2/v3cpu/troupe.py`). One net(x; z) as in `maker.py`. Every problem keeps four *voices* (place, order of inputs, code). A step: eight problems hear 64 new codes at three likely places on 128 of their rows; voices are drawn by the left-out loss of a quick
smooth readout (36 products of waves, .26 ms, ranks like the slow kernel: correlation .94 to .99); then net and codes follow the gradient three times. A new problem: codes of the maker at the likely places, the best moved by the labels, six speak.

**What went wrong first, two explanations separated.** Maker from 16 full problems, words alike to .77, births .645, .533, hardly better than nobody taught. (a) Words too poor; (b) the rule: codes fitted one by one leave the space between them without meaning. *Test:* a new maker
taught on the words of the old one, codes from the prior: .636, .506. So (b) is a good part. *Remedy inside the rule:* the net has to serve a neighbourhood of every code (40% fresh noise in the code), full prior, labels trusted at .3 when voices are drawn: words .81, births .631, .510 at equal steps. The rest to .601, .474 is (a).

**Six questions.** 1. *Limitation:* the form in which experience with operations is kept. 2. *New computation:* a joint search for places, codes and a shared generator across problems. 3. *Why it should help:* it is what the exact kind does, learned. 4. *Cheapest rival:* the same words in a covariance bed; recall of the words; a maker nobody taught
with the same search in the new problem. 5. *What would refute it:* the maker of the life not under the untaught one, or level with a foreign one (capacity), or level with the bed of the same words (form does not matter). 6. *Next if it holds:* the words of a life as the proposal prior in a deeper composition and in NESTED2; if not: teach longer or more problems (training) before the idea is dropped.

**Test program:** `experiments/swm3/v3cpu/troupes.py`: lives of 48 full problems, three unmarked kinds; new problems of these kinds and of three absent ones at 64, 256, 1,024 rows, places found by the learner; arms: maker after all problems and after a quarter, foreign, untaught, recall, bed of the same words, strongest conventional learner, true operation.

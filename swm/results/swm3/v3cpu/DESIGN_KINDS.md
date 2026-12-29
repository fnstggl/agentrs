# Kinds of operation: does experience make NEW operations cheaper to learn? (design, 17:22 UTC 2026-12-29)

**Limitation it attacks.** Everything so far pays only when the very same operation comes back (V91, GPU rounds 45 and 46). An operation nobody has met costs as many labels after 16 problems as at birth. That is the reason why more experience gives little: it is stored as *things*, not as *what things here are like*. GPU round 47 asks the same with a network; the GPU worker asked for an independent set.
**World** (`kinds.py`). A kind = a random form with habits (how constants, turn and shift vary over its operations). Every problem has an operation of its own that never returns, a known readout of its own with 2 to 4 classes, 24 paid labels in the past, up to 48 in a test. Kinds are drawn, so *kinds are the units*. Not told: the form, that there is a kind, any value.
**Learner** (`manner.py`). u(x) = features(x) . w. Without experience w is a smooth random field (generic reader). With experience the mean and the full covariance of w are those that make the labels of past problems likely (Monte Carlo EM, every past problem keeps its particles; a tenth of the past is only forecast and says when to stop). It is textbook empirical Bayes. It is meant as the strong conventional rival of any network that claims to learn kinds.
**Arms.** none; *thin* (one learned size); own past of 16, 64, 256, 1024 problems; *mixed* (as many problems, each of another random kind: repairs the generic reader, knows no kind); *foreign* (past of one other kind); *recall* (the operations of the past themselves as candidates, no abstraction); *told* (mean and covariance of 3,000 true operations, privileged); truth.
**Two explanations of a gain.** (A) It learned the kind: own beats mixed and foreign, grows with the number of past problems, foreign harms or gives nothing. (B) It repaired a poor generic reader: mixed does as well, no growth beyond a few problems.
**The six questions.** *Limitation:* above. *Why this mechanism:* the smallest one in which a kind can be stored at all. *Prediction:* A. *Falsifier:* own not above mixed at 8 and 24 labels over kinds. *Cheapest decisive test:* 12 practice kinds, 25 minutes on one core. *If it fails:* the information of 24 labels a problem does not suffice to learn a covariance; then fewer problems with more labels each.

## Practice screen (17:40 UTC, 12 kinds, 64 new operations each, 128 questions; `SCREEN_kinds.json`, `.jsonl`; intervals over kinds)

| past problems of 24 labels | 0 labels | 8 | 24 | 48 |
|---|---|---|---|---|
| none | .823 | .740 | .638 | .572 |
| 16 of the kind | .794 | .720 | .625 | .563 |
| 64 | .777 | .702 | .611 | .551 |
| 256 | .760 | .684 | .594 | .535 |
| **1024** | **.753** | **.671** | **.586** | **.526** |
| 256, each of another random kind (*mixed*) | .817 | .727 | .630 | .566 |
| 256 of one foreign kind | .835 | .745 | .645 | .582 |
| told: mean and covariance of 3,000 true operations | .740 | .644 | .554 | .495 |

**Every step of four times the experience pays**, +.012 to +.019 at 8 labels, all intervals above zero; own over mixed at the same number of past problems +.044 [.023, .064] at 8 labels, +.036 [.025, .047] at 24, +.031 [.020, .041] at 48 (12 of 12 kinds each); a foreign kind gives nothing and harms at 48 (-.011 [-.021, -.001]). About half the labels: 24 labels after 1024 problems are worth some 44 without experience. Learning takes 10 to 50 seconds on one core. *Thin* (one learned size) gives nothing. A noise term gives nothing (two kinds). *Recall* of past operations as candidates is worse than no experience from 24 labels on (two kinds).
**Explanation A holds in the screen.** Room above: +.027 to +.033 to the same prior told from true operations, and the truth (.11) is far below, so neither more past problems nor better curves for one kind exhaust it.

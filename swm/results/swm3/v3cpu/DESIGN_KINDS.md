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

## Practice since the screen (18:00 to 18:32 UTC)

- *Steps:* the screen was training-limited. 200 instead of 60 rounds, a weaker pull to the generic covariance (4 instead of 24 problems) and a step beyond the EM step: at 1024 problems .618 to .591 after 8 labels (kind 0), at 64 problems .694 to .637 (kind 0). `dev/kinds_settings_dev.log`.
- *Reading:* 320 instead of 160 slice steps, up to .010 better at 32 labels; then going on from 8 labels equals a restart (.3695, .3702).
- *An unmarked stream of four kinds* (1,024 problems, one stream): a mixture of six such learners sorts the stream itself: .686 / .573 / .511 after 8 / 24 / 48 labels against .700 / .588 / .522 of the single learner with more rounds (other seeds .691, .690 at 8). `dev/kinds_discovered_dev.log`. Next experiment, not this one.
- *Pointwise control* (R000080/F129), one practice kind with either sign: level at 0 labels by construction, .608 against .543 of the learner after 8.

## Registration (`kinds1`; written 18:32 UTC 2026-12-29, before the packet is drawn; the secret salt is made after this commit)

**Question.** Does experience with a kind of operation make operations of that kind that were never met cheaper to learn, and because the learner has learned *what one observation says about another*?
**Units:** 24 kinds drawn by `kinds.py` with a secret salt (nobody has seen them; filters as in the code: not flat, not one input, not lines, not all alike). **Every kind is given either sign, at random for every operation**, so a typical operation is zero by construction. A kind has 1,024 past problems of 24 labels and 32 new operations, each asked twice, once with the sign turned, with the same rows, readout and 64 questions (*twins*; the learner is not told; every problem is answered by itself). The *mixed* past has 1,024 problems, each of another random kind.
**Learner, frozen:** `manner.py`, 192 features, 200 rounds, weight 4, over 1.8, 320 slice steps, 256 kept particles. It reads the public file only.
**Arms.** none; mixed 1024; own 64, 256, 1024; foreign (1024 of the next kind); *pointwise* (at every row the very forecast of own 1024 before any label, but what rows say about each other from the mixed past; and the same from the generic reader); own or mixed, foreign or mixed (half the belief each, then by what each had said of the labels before hearing them); recall (operations of the past themselves); told (true operations, privileged). Labels 0, 4, 8, 16, 24, 32, 48. *After 8 labels:* on with 24 new ones, with the twin's replies at the same rows, with the old 8 again, and a restart with all 32, equal steps; then restored.
**Statements** (24 kinds, 95% t, loss of the questions; every bound named above zero):
1. *New operations are cheaper after experience with their kind:* own 1024 over none and over mixed at 8, 24 and 48 labels.
2. *It grows with experience:* 1024 over 256 and 256 over 64 past problems, at 8 and 24.
3. *It learned how to use evidence, not only better guesses:* own 1024 over pointwise at 8 and 24.
4. *Of this kind only, and safe:* over foreign at 8, 24, 48; and foreign beside mixed loses at no number of labels more than .01 against mixed alone.
5. *Abstraction, not recall:* over recall at 8, 24, 48.
6. *Further labels are used:* on over again and over crossed; not worse than a restart by .005.
**Always reported:** labels own needs to reach what mixed reaches with 24 and with 48 (measured between the seven counts, no ratio quoted from elsewhere), how many new operations pay back the 24,576 past labels, seconds, every kind, the gap to told and to the truth.
**Expected, in writing:** 1: +.05 over mixed at 8 and 24, +.04 at 48; 2: holds, +.015; 3: holds, +.04; 4: first part holds, the second is open (practice -.009 with a poorer estimate); 5 holds; 6 holds. Labels for what mixed reaches with 48: about 24.
**If 1 holds and 3 fails:** pointwise knowledge only, the line gets no credit for learning to use evidence. **If 2 fails at 1024 over 256:** the covariance is exhausted, the next learner must be richer (several kinds, or a net on top).
**Not shown even if all hold:** kinds that come mixed and unmarked; unknown readouts, places and depth; choosing what to ask; one single graph instead of 256 particles.
**The packet is also the independent set for the GPU worker's round 47**; its answers are judged by the same program. **No looking** before 24 of 24 files; one reading by `kinds.py judge`; then an independent verifier.

**Drawn 18:47 UTC** (after the commit of the registration, 956bed5e3, frozen clone). Public file `KINDS1_public.npz`, sha256 3b8d8a7485120883b890ef51c8293e77e610a755cf632cc79b99b4ae68954353. Private file sha256 29833108aaedb2892e44e752b447e18b6fcdd8a9376ef682573213b956a034f3; the salt's sha256 9b92a8fe2c96ec27c2e268dc0f5a4890e0fb41fe0ae1cb22690a4a630538e229. Both are published after the last answer is in.

**Correction after the verification (`VERIFY_kinds1.md`):** the sentence above that a typical operation is zero by construction is wrong: only the mean is, a typical operation up to sign remains and explains more than half of the lead together with tuned smoothness.

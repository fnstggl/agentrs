# A learned maker of operations (design, 22:08 UTC 2026-12-29)

**Limitation, found by controlled replacement.** In full problems (unknown places, unknown readout) births from a kind gain little (`DESIGN_KINDRED.md`, V96). It is *not* the places (told: +.01), *not* the number of relatives (256 instead of 32: nothing), *not* the search (six times wider: nothing), *not* one hypothesis instead of five (nothing). It is **the form in which the kind is held.** With the kind known exactly (1,000 operations from its generator as hypotheses) the loss at 64 rows is .829 against .85 to .87 of any covariance bed in the same problems (true operation .804). Where places and readout are known the room is large: at 8, 24, 48 labels the covariance of 3,000 *true* operations gives .526, .422, .368, the exact kind .386, .261, .223 (six practice kinds, `dev/exact_kind_known_readout_dev.log`). Even 300 exactly known operations beat that covariance at 8 labels (.453). My registered learner of V95 can therefore never get there, however long it learns.
**Mechanism** (`maker.py`). What the operations of a kind share is how they are *made*. u(x) = net(x; z) with a short normal code z that turns gains and thresholds of every layer, either sign. Learned from the labels of past problems alone: the probability of all 24 labels of a problem together, averaged over 96 codes drawn from the prior, is raised by gradient. Nobody says a code, an operation, a value. A new operation: 8,192 codes weighed by what they say of its labels.
**Six questions.** *Limitation:* above. *Prediction A (a kind is a way of making):* own maker beats the learned covariance and the covariance of true operations at 8 to 48 labels, more with more past problems. *Prediction B (capacity only):* the maker of a mixed past or of a foreign kind does as well as the own one. *Prediction C (recall):* the maker has only stored past operations: then it fails for new ones far from every past one. *Falsifier:* own maker not above own covariance at equal labels and at equal seconds. *Cheapest decisive test:* two practice kinds, then all, then fresh secret kinds. *If it fails:* training adequacy first (loss still falling = training-limited).
**First trial** (two practice kinds, 1,024 past problems of 24 labels, 3,000 steps, about 13 minutes on a shared core; `dev/maker_first_dev.log`): loss of new operations at 0, 8, 24, 48 labels

| kind | learned covariance (V95's learner) | covariance of 3,000 true ones | **maker** | exact kind |
|---|---|---|---|---|
| 1 | .781 .618 .560 .525 | .785 .572 .537 .511 | **.736 .467 .424 .409** | .726 .381 .242 .173 |
| 4 | .765 .662 .510 .417 | .764 .624 .444 .327 | **.735 .482 .292 .256** | .735 .418 .183 .138 |

Still falling at the last step: training-limited. No claim before fresh kinds.

## What practice taught (kinds "dev words"; `dev/maker_settings_dev.log`)

- *First version:* in kind 0 the maker became surer and worse with every label (.778, .845, .919 at 8, 24, 48): it could not make those operations and did not know it. **Second version:** every code has an unknown roughness (0, .3, .7, 1.4 units of the operation, shares learned), sign and roughness are summed out, codes are drawn by the labels and moved by elliptical slices. Kind 0 .703 .610 .566 (a covariance of true operations .708 .633 .586).
- *Settings tried at 1,500 steps, first version:* width 32 or 48 level, 3 code numbers worse, 10 worse, 16 problems and 288 codes a step worse, learning rate .01 unstable in the first version, best in the second. Chosen: 2,000 steps, .007, 6 numbers, width 48, 96 codes, 48 problems a step (about 400 s of one core).
- *Same past, at 0, 8, 24, 48 labels:* maker .701 .338 .272 .231, .731 .327 .254 .220, .646 .341 .305 .282 (kinds 2, 3, 5); covariance with 900 rounds (280 to 330 s) .742 .467 .358 .317, .768 .427 .316 .277, .678 .423 .357 .327.

## Registration (`makers1`, written 22:57 UTC 2026-12-29, before the packet is drawn; the secret salt is made after this commit)

**Question.** Is a kind of operation better held as a learned way of making operations than as a mean and covariance, both learned from the labels of the same past problems, and is that experience with the kind?
**Units:** 16 kinds nobody has seen, packet and rules of `kinds1` (`kinds.py draw`, another secret salt): 1,024 past problems of 24 labels, 64 new problems (32 operations in either sign), 64 questions, 0 to 48 labels; places and readouts known, operations never return exactly (but the nearest past operation of a kind is alike to about .99, reported for every kind; so nothing is said about operations unlike the past).
**Learners, frozen:** `maker.py` (settings above) from 1,024, 256 and 64 past problems of the kind, from the mixed past, from the past of the next kind; covariance (`manner.py`, 1,200 rounds, best round by held-out problems, about the maker's time) from the same 1,024 and from the mixed past. Privileged: covariance of 3,000 true operations; 20,000 true operations as hypotheses (*exact*). Every problem is answered by itself; twins and `crossed_y` are used by the crossed control only.
**Statements** (16 kinds, 95% t, loss of the questions, every lower bound above zero):
1. *Better form:* own maker over own covariance at 8, 24, 48 labels.
2. *Better than any covariance could be:* over the covariance of 3,000 true operations at 8, 24, 48. [Wording withdrawn 06:56 UTC 2026-12-30 after the verification: that reference is no bound for covariances. Read: "than the covariance matched to 3,000 true operations". The likeness above is .975, not .99.]
3. *Experience with the kind, not capacity:* over the maker of the mixed past and over that of a foreign kind at 8, 24, 48.
4. *It grows:* 1,024 over 256 past problems and 256 over 64, at 8 and 24.
5. *It goes on using labels:* after 8 labels 24 more over none, and over the twin's replies.
**Always reported:** the gap to *exact* and to the truth, 256 problems of the maker against 1,024 of the covariance, mixed maker over mixed covariance, change of the lead between 8, 24 and 48 labels (positive learning with declining relative performance is said if it is so), every kind, the half of the operations least like the past, seconds.
**Expected, in writing:** 1: +.12, +.08, +.07; 2: +.05, +.05, +.04, the least certain, one or two kinds against it; 3: holds, +.15 and more; 4: holds; 5: holds. The gap to *exact* stays .05 or more at 48 labels.
**If 1 fails:** practice misled, the covariance stays. **If 3 fails at the mixed past:** capacity, not experience. **Not shown even if all hold:** unknown places and readouts, unmarked streams, operations unlike the past, buying, cheaper total labels.
**No looking** before 16 of 16 files (`kind.N.npz`, `told.N.npz`); one reading by `makers.py judge`; then an independent verifier. The GPU worker builds its own maker with another training rule (its round 51): the packet is open to it too, answers judged by the same program.

**Drawn 23:07 UTC** after the commit of the registration (4cab72fa0, 23:06, frozen clone). Public file `MAKERS1_public.npz`, sha256 e4d810a7e3ea2e53594921c2a6c6c5cd765d45d150af843081d43cb56ee8de75; private file sha256 22dbc6938b78dd5489fcc81279b9f727bea9830f19ea0159cf76cc250d402159; the salt's sha256 3d123e8aa094644f0c11cae6fa5417ec045fbe1fbdf20d71c4c5f8cb26b628c8.

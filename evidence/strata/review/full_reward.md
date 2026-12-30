# Does the measured gain survive exact conditioning?

On the same 800 practice challenges, the immediate advantage for
learned credit over direct planning fell from **0.283 to 0.243 percentage
points** when the scorer used all compatible proposal strings. The
companion advantage fell from **0.184 to 0.130 points**. The 128-copy
estimates were substantially higher in absolute terms. Both mean
differences remain positive under full-support scoring.

| Original policy | Immediate, 128 | Immediate, full | Companion, 128 | Companion, full |
| --- | ---: | ---: | ---: | ---: |
| Credit | 25.037 | 19.758 | 26.922 | 19.562 |
| Plan | 24.754 | 19.515 | 26.738 | 19.432 |
| Initial | 9.521 | 7.086 | 13.218 | 8.964 |
| Early | 24.562 | 19.405 | 26.446 | 19.298 |
| Blind | 21.463 | 16.486 | 22.812 | 15.861 |
| Entropy | 24.195 | 18.833 | 26.074 | 18.781 |
| Shifted | 16.345 | 13.103 | 18.429 | 13.290 |

All entries are percentage-point gains over the corresponding
no-question baseline, with the companion already present for the
last two columns. Histories have equal weight and 100 lessons each.
Credit's immediate advantage was positive in all eight histories,
ranging from 0.020 to 0.399 points. Its companion advantage was positive
in six, ranging from −0.125 to 0.300. Credit and plan chose the same
offer in 526 immediate and 479 companion decisions. Across all lessons
credit won, tied and lost on full support 136, 595 and 69 times
immediately, and 146, 556 and 98 times with the companion.

## Scope and method

Freeze the recorded choices, their planning banks, the opening
measurements and the 16 practice goal words for each history and
lesson 1000 through 1099. Recompute only the scoring distribution.
Every compatible one-band proposal string and mode gets unit weight.
Distinct strings can give the same clipped path. Over all lessons this
gives 1,458,398 weighted atoms. Take the union of the chosen offers
within each lesson, 5,544 distinct lesson and offer pairs. The extra
measure scores those offers, a blank, the companion and the goal words
under the supplied model. It obtains no further teacher replies.

For each answer bin and each candidate atom in that bin, count exact
matches to every atom including itself over the 16 goals. The
largest total is the contribution of a single representative in the
bin. Add contributions and subtract the corresponding baseline total,
then divide by 16 times the number of compatible atoms. The companion
case uses joint reply bins throughout. The [reader](full_reward.py)
uses integer frequencies and rational means. [Fixtures](test_full_reward.py)
check explicit pair comparisons, repeated histories, a negative return
and a 52,488-atom case.

This post hoc check removes finite-copy variation from the scoring
distribution. It also changes which representatives are eligible.
The 16 sampled goal words still affect every score and the medoid is
chosen on those same goals. The estimates concern this practice
objective only. They do not establish an advantage on new two-band
materials or a deployment ranking.

## Reproduction

Run from the evidence directory on a single CPU thread.

```sh
python -m unittest strata.review.test_full_reward
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m strata.review.full_reward
```

The portable run checks the course archive hashes, model commitments,
opening, design, sampled feedback, target digests, sampled gains, direct
plan and entropy forecasts. The optional `--local` run also reproduced
all five network forecast digests, choices and prediction errors from
local checkpoints. Neither mode revises any choice. The portable run
uses the original recorded network selections.

The [summary](full_reward.json) lists policy order and per-history
digests. With `--rows` the reader checks that summary and emits the
[ledger](full_reward_rows.xz.b64) as base64-encoded LZMA-compressed
JSON. Index by history and then lesson offset. Each entry stores
the two choice indices per arm, support count N, paired original
numerators and paired full numerators, in that order. Divide the
originals by 2,048 and the full values by 16N. The first column in each
pair is immediate. The second includes the companion.

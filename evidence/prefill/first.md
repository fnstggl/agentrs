# First learned revision — fitting the measured conflicts was insufficient

Hold D09. On the [original schedules](screen.md) the
[learned proposals](credit.md) fit all 192 structural prefixes.
The original local method also did. The learned graphs scored below
the empty-memory graph at 16 on **both** required changes. The
independent conventional prior won both cold comparisons against
live at 32. A higher fitting proposal count does not rescue this.

| Buyer | Law | Live 16 | Refit 32 | Live new 32 | Prior 16 | Prior new 32 | Empty |
|---|---|---:|---:|---:|---:|---:|---:|
| Information | Last | 771 | 771 | 926 | 921 | 1,020 | 957 |
| Information | Total | 699 | 699 | 926 | 829 | 953 | 881 |
| Cluster | Last | 787 | 787 | 1,126 | 946 | 1,209 | 957 |
| Cluster | Total | 721 | 721 | 1,083 | 832 | 1,138 | 881 |
| Fixed | Last | 787 | 787 | 967 | 946 | 1,108 | 957 |
| Fixed | Total | 721 | 721 | 897 | 832 | 1,027 | 881 |

Hits out of 2,048 per column. Keep, invert and shifted controls
were perfect for the calibrated live path. The [full ledger](outcomes.json)
preserves every arm and paired group. Live minus the calibrated
empty graph on Information at 16 was −9.08 and −8.89 percentage
points. One practice history with 16 generator groups gives
very weak precision. The illustrative simultaneous Hoeffding
bounds over 690 paired contrasts have half-width 113.06 points
before clipping. They cover generator variation under independence,
conditional on this training history and design. No confirmation,
exclusion of small harms, or independence of the multiple reuses
of each group is claimed.

## Localization

The [independent pool replay](review/effects_check.md) reproduced
the choices and scores. Training developed a useful search bias.
With the same paired tape and selection rule, live yielded 146,429
exact fits among 442,368 structural proposals, including repeated
trials. The untrained, blinded and shifted procedures yielded zero.
Individual got 24,305 and the local rule 128,574. Live at 1,000
investigations already fitted all structural tapes and beat the
final network on both 32-purchase Information grades. There is no
monotone learning conclusion. Individual beat live on both early
Information changes. The exact expected goal rate on Information
at 32 was 45.13% for the selected graphs, 57.15% for the best
exact ties and 58.77% for the best proposed graphs. Maxima use
privileged information. See [cold comparison](review/exact_goals.md).

The [state intervention](review/memory_check.md) separated all 72
eligible early pairs and the cut merged them. Frozen refitting
kept 352 of 1,135 later pairs both correct, a new fit got all
1,135. Removal, sham and restoration matched the specified graph
and answer checks. This collectively isolates memory use. Early
removal **improved** the fresh score. Of 12,288 structural answers
across the three schedules, live repaired 1,523 empty mistakes but
broke 2,551 empty successes. At 32 a new graph repaired 2,524 and
broke 2,113. Same cases across schedules, no extra sample size.

The [evaluator-only intersection](review/interference_check.md)
retained only predicted links that are true. In the 16 comparison
live rises from 4,486 to 6,811. Giving it the true update law too
raises this to 6,918. At 32 the corresponding sequence is 5,925,
8,048 and 8,088. The intersection can violate full assignment
constraints and requires hidden truth. The source of many errors
is committing to **unobserved inputs**, including when none of
the real writers ever appeared. This motivates one final
[selective assignment revision](options.md). No reuse, learned
acquisition, invention, retention or promotion claim.

## Work and reconstruction

One history of 10,000 investigations, 320,000 replies, 1,358,179
tokens and 738,179 key invocations. Measured practice 23.01 CPU s.
Live training used 40.31 CPU s, including 18.69 in the update
regions and 500 Adam steps, peak 361,424 KiB. Four further runs
include the uninterrupted audit. [Practice and training check](review/lesson_check.md)
matched every stored update and both moment tensors. The
[archive](learned/manifest.json) includes commitments, all lesson
batches and optimizer step measurements without weights. The
seven deployment methods shared the cold acquisition records.
Fitting used 161.71 CPU s plus 7.89 for model setup. Deployment
and grading used 124.01 CPU s including 31.18 on 2,160 interventions
and 34.21 on calibration. Timings exclude external process startup,
some I/O, design and separate reviews. No matched-work advantage.

After [reproducing training and cold purchases](reproduce.md)
the following replays the second stage from the same directory.
The independent readers give their own commands in the linked notes.

```sh
for buyer in information fixed cluster; do
    python -m prefill.effects "$d" "$buyer"
    for n in 16 32; do
        python -m prefill.evaluate "$d" "$buyer" "$n"
    done
done
python -m prefill.learned_data match "$d"
python -m prefill.learned_data unpack "$d/recorded"
python -m prefill.outcomes "$d/recorded" | cmp - prefill/outcomes.json
python -m prefill.interference "$d/recorded" | cmp - prefill/interference.json
```

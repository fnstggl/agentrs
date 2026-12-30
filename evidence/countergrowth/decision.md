# D09 hold • the writer used feedback, the investigator often mispredicted it

Second and last round on these two photographs. Retire this source.
No new capability claim outside this development setup. The system
induces the wiring of a real D01 computation in an engineered language.
It did not invent the language. Conventional search wins.

## What was learned

Across 32 hard wirings with 128 test rows each, the program matching
the hidden grouping and both disjoint differences was available 32/32,
selected 9/32 at eight, 28/32 at sixteen, 32/32 on a fresh rebuild at 32.
At both refits the locked graph beat even the best possible test-informed
two-slot remapping of the early graph on 21 tasks. Its aggregate 3542
exceeded that diagnostic ceiling of 2853. This is a representation
effect in this experiment. Cut the operand and correctness falls to 2168.
The sham and exact restoration recover 3542. A cut alone cannot show
that the architecture was novel or more efficient.

| Correct of 4096 on hard | 16 | 32 |
|---|---:|---:|
| True editor, graph locked at 16 | 3542 | 3542 |
| Hide answers 9 to 16 from editor only | 2768 | 2780 |
| Replay first eight to editor | 2738 | 2744 |
| Invert answers 9 to 16 for editor | 2088 | 2184 |
| Pool eight orderings, locked | 3542 | 3542 |
| Reverse order, locked | 3542 | 3542 |
| Empirical agreement, locked | 3456 | 3456 |
| Trained blind buyer, own purchases | 3423 | 3423 |
| Disagreement buyer, own purchases | 3501 | 3501 |
| Passive, own purchases | 3327 | 3320 |
| Conventional group comparisons, majority of tied winners | 3653 | 3713 |
| Fresh same-critic rebuild at each cap | 3542 | 3713 |

At 16 the chronological rebuild is an identity check. The conventional
method knows both possible rule families. That advantage is material.
The writer also ties its own pooled and reversed competitors that do
not have those rules. Graph retention through 32 did not help. Both
keep and relabel scored 4096/4096 at both caps. These are controls,
not a population safety guarantee. Price .02 stopped at 377 total labels
and 3195 correct, versus 508 and 3542 at zero price, fixed 512 and 3542.
There was no matched compute comparison. Trial CPU totals are in
checked.txt and practice used about 50 process seconds separately.
The 32 cases share two images, so do not use rows as independent trials.

Against the trained blind policy the writer with active selection wins
six tasks, loses three and ties 23. Against disagreement it wins three,
loses two and ties 27. There is no robust buyer advantage. Realized
one-step improvement signs on the selected actions were right 52/256
vs 205 always guessing no positive gain. A positive conditional mean can
coexist with a low frequency of improvements. This alone does not refute
expected utility. It fails to demonstrate reliable sign prediction.

## Where the mechanism breaks

1. The buyer heuristically reweights only twenty current partitions,
   while the writer refits and rescores all 238. Post-hoc replay
   recovered both decisions exactly on only 140/256 actions. Actual
   versus reversed final reply to the editor alone gave 3542 vs 3069
   at identical output fits. Eighteen of 32 final prediction vectors
   changed. The channel matters. Replacing its forecast with exact
   simulation is possible. The replay did not test new purchases.
2. The four cases in cases.txt explain all 171 missed decisions relative
   to restart. Early error counts were 5/4, 3/3, 1/2 and 0/1 (locked
   vs eventual graph). The next 16 produced 8/1, 5/2, 6/3 and 9/3.
   Neither head changed any predictions in those cases. The later
   answers resolve a structural ambiguity that two frozen bins cannot
   express. All four correct structures already existed in the bank.
3. Next mechanism to test elsewhere: use the actual writer on both
   potential answers, and select the intervention by estimated reduction
   in irreversible error from merging states before the lock. Require
   credit over a trained blind buyer AND exact enumeration and pooled
   rivals. Do not infer value from forecast fidelity. Do not train on
   these photographs again. No G2-v2 promotion, transfer or RSI.

## Reproduction

Frozen source 3dc89777fac8a2714096f92578cd6251fbc06335. Methods and
failure log in methods.md and repair.md. The study stream is packed losslessly.

    base64 -d dataaa.txt | xz -d > study.jsonl
    sha256sum study.jsonl
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=..:../branching
    python recount.py
    python attribution2.py
    python misses.py
    python fork.py > replay.jsonl
    cmp replay.jsonl forks.jsonl
    python compare_forks.py

Expected study SHA256 is
4d5ed5f4492a6179e9d46a00b6c05f00d7f15bd78580be91dac690d85728e7ce.
Full trial, fork and corrected audit stderr were empty. The initial
attribution report assumed extra control columns for non-active buyers
and stopped after the active summary. See audit_abort.txt and counts.txt.
The corrected report uses the recorded initial decision and skips absent
controls. No rerun of the experiment. The second decoder reconstructed
2880 counts from the same publication. This is author verification.

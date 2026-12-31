# Independent check of width observability

Run from the evidence directory with NumPy on one CPU thread.

```
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest spacing.review.test_check_width
python -B -m spacing.review.check_width | cmp - spacing/review/check_width.json
```

The reader imports no application code. It regenerates the canonical D01 graphs, executes their straight-line operations with delayed writes, and checks each terminal count against a separate path calculation. For Fuse, find the maximum number of disjoint active boundaries on a line. Greedily taking the leftmost available edge attains this count by replacing any conflicting first edge of an optimum. This proves agreement with the host's greedy rule for the total. The tests also compare the recurrence directly to greedy counts on all 32,768 masks of 15 boundaries. Head fitting uses rational elimination of the normal equations, followed by projection onto their row space for the minimum norm solution. Head parameters in this reader are for magnitude and the sign is applied separately.

The whole preflight record reproduced byte for byte in about 2.6 CPU seconds. This covers 40 reference graphs over 200 measured lines and 5,120 fresh lines, the installed, overlap, sign, no-growth and joint controls, and the two small enumerations. The `refit` vectors give within-one hits, exact hits and total absolute error in that order. With known coefficients the graphs gave 5,120 exact answers. Estimating them from five very short witnesses gave only 84 within-one hits for Touch and four for Fuse out of 1,024 each, despite full column rank. Rounded short responses can leave large uncertainty about long lines.

## Small support

The nine-symbol fixture takes its scale from the 18-symbol source after the normal shuffle and shuffles a single set of nine edge pairs separately with the same key. The record contains unsigned widths. Canonicalize the edge colors in order of first occurrence in the binding. All 60,480 representatives have distinct 9 by 9 compatibility matrices, checked directly. Enumerate all 9,537 integer scale triples and all legal join counts on each line, matching the recorded widths. For each scale C ≥ 16 gives at most one compatible count per line. Match the resulting vectors to each law's assignment signatures, keeping multiplicity of the scales.

At 16 all four small transcripts isolate the correct law and one binding up to renaming. For Fuse at 61500 there are two possible scales for that binding. At 32 all four isolate one binding and scale. Some scale vectors initially permitted by the rounding intervals have no compatible assignment. The receipt reports these counts separately. This limited fixture cannot establish identifiability at the larger size.

## Which differences can calibration conceal?

For the complete ordered-pair language, equality of two rows in the join matrix identifies equality of right colors. Equality of columns identifies equality of left colors. Incidence matches each right class to exactly one left class. Thus only a simultaneous color permutation remains. With 18 glyphs there are 18! / (2⁹ × 3!) = 2,084,106,024,000 different relations for each structural law. Keep and Flip share a count graph with opposite coding.

This distinction survives an arbitrary exact fit of the given head. On a two-glyph line of fixed weight, a join reduces a true width magnitude by at least two. Each row has six smaller values for Touch and Fuse, one for Repeat and no variation for Keep. A different head slope cannot hide a different incidence row in an exact fit. Reversing the slope would require the complementary row, whose size is unavailable. The same test applies on the support of length 24 goals. For fixed penultimate glyph p choose a filler that does not join into p under either candidate. Such a filler exists since each column excludes at most six. Repeat that filler 22 times and vary the last glyph. Counts contributed before p are constant across that row.

For matching incidence but different temporal rules, use a self-joining u and a non-self-joining filler v that cannot join into u. Compare lines ending with one, two or three copies of u, padded on the left with v to the same length. Touch contributes 0, 1, 2 and Fuse contributes 0, 1, 1. An exact fit to the true Fuse answers using Touch would have to change the rounded prediction by at least two at the first increment and zero at the second. A constant slope cannot do this at positive fitted magnitudes. In the opposite direction the repeated Fuse count already prevents the fit. Length three suffices and shorter words cannot expose overlap.

Even unknown integer scales can in principle be determined after the relation is known. Eight nonjoining glyphs at the two uniform weights reveal A and A+B. A line with eight joins then identifies C since its entire subtraction is an integral C pixels. Repeating u nine times suffices for Touch, sixteen for Fuse, and nine of any one glyph for Repeat. For Keep, C is unused. This argument concerns exact responses over the possible input space. It does not bound the one-pixel score of an approximate competitor or certify that a buyer can identify the relation within budget.

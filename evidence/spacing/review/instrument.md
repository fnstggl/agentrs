# A 29-purchase inverse and a 32-purchase one-pixel certificate

The conventional procedure identifies all **observable** structure in
the [line-width family](../plan.md) using at most 29 legal terminal
measurements. At 32 it satisfies the primary within-one-pixel criterion
on every legal line of length at most 48, under the registered real
least-squares rule. This gives a ceiling for a **fresh** 32 reconstruction.
The procedure does not identify the program by 16, and does not show
that a program frozen at 16 could reach the same ceiling.

From the evidence root run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest spacing.review.test_instrument
python -B -m spacing.review.scan_check
```

[The instrument](instrument.py) uses no application imports.
`recover(ask)` returns a host-shaped specification and the paid tape.
`run(ask)` also buys the calibration remainder. The [reader](scan_check.py)
passes only the measurement function into the instrument. Once fixed,
the result is compared to the source. The [receipt](scan_check.json)
contains all 40 tapes, returned choices, costs and score commitments.
The reader checks calls and lengths independently of the host.
The 40 cases consumed 1,280 signed replies and 19,238 glyphs and weight
settings. All 5,120 held lines scored within one pixel. Of those, 4,659
matched exactly, including 933 Touch and 973 Fuse lines out of 1,024
each. Exact integer parameters are used for experimental design and as
a separate correctness diagnostic. Final scores use a fresh least-squares
fit on measured widths. No learned history or stored font is an input.

## Recovering the law

Write a glyph type as 3L+R. Globally permuting the three classes preserves
all answers. Call glyph zero the anchor. Use positive magnitudes after
recovering sign. Let h be the first commissioning magnitude. Then
16h−8 ≤ 2A ≤ 16h+6. After both prescribed purchases, take 16 copies
of the anchor, first normal and then bold. Half the difference is B.
If the normal response is at least 16h−8, it equals 2A and the anchor
does not join itself. A self-joining anchor incurs at least 16 pixels
of loss, putting the response strictly below that threshold. This also
works for the Repeat and no-join controls.

All remaining lines are half bold. A length-16 answer for j joins is
2A+B−floor((Cj+3)/8). Distinct j give distinct answers because C≥16.
Use the following binary words, with 0 representing the anchor and 1
the glyph under test, once for each of the 17 other glyphs. The entries
are join counts in order of type 0 through 8.

| Anchor | Word | Touch | Fuse |
|---|---|---|---|
| Loop, set type 0 | 1100001101111110 | 15 5 5 6 10 3 6 3 10 | 8 3 3 4 7 2 4 2 7 |
| Nonloop, set type 1 | 0011111111100001 | 9 0 0 3 10 2 1 0 8 | 5 0 0 3 6 2 1 0 4 |

For any fully joining run the loss from the unjoined width is
floor((15C+3)/8) under Touch or Repeat and C under Fuse. Within each
law the value determines C. The only collisions across laws have losses
30 and 32. In either case the two candidate C values differ by at least
14. One length-two mixed-weight word with a joining boundary separates
them. The [certificate](certificate.py) checks this over every A,B,C.

### Loop anchor

Find the first scan result different from the homogeneous anchor result
plus B. At most one other glyph has the anchor's exact type. In Repeat
all other glyphs yield a different scan. Measure 16 copies of this
glyph. If the response differs from the homogeneous anchor's, the new
glyph is a nonloop, so this response gives 2A+B. If equal, the two are
distinct loops, or the law is Repeat. Alternating them eight times
gives 2A+B. Now use the anchor loss to determine C and overlap, including
the short tie probe if needed. Repeat gives the distinct-loop scan
count for every glyph. A balanced font cannot do that.

The structural case leaves one further type 0 and four groups of four
glyphs, corresponding to the type pairs 1/2, 3/6, 4/8, 5/7. Choose the
first member of 4/8 as type 4 to fix the remaining color symmetry.
Each group contains two copies of each of its two types. The four
words `PAIRED` in the instrument each take the anchor, the chosen
type 4 and the four members of a group as possible symbols. Enumerating
the six two-of-four assignments gives six distinct join counts for
each word under its law. One reading per group resolves all four
glyphs. This takes at most 4+17+3+4 = 28 purchases.

### Nonloop anchor

Only types 1, 2 and 7 have zero scan joins. Their six copies include
the anchor. Thus six consecutive zero scans certify a no-join control.
Sign distinguishes Keep and Flip. Their C and unused edge labels are
unobservable. The returned 24 and balanced dummy labels are placeholders.
The Repeat labels are similarly unused.

For a structural font find the first positive scan. Measure 16 copies
of the corresponding glyph. If it is a loop, its loss gives C and
overlap as above. Otherwise alternate this glyph with the anchor in
both orders for 16 positions. If both directions join, both losses
agree, and the fully joining run rule applies. If only one direction
joins, the counts are 7 and 8, so the larger loss gives C exactly.
The six loops have scan counts at least 4, all other types at most 3.
Their counts are at least 8 under Touch and less than 8 under Fuse.
This identifies the mode using the existing measurements.

The six nonzero scan categories each specify one type. Choose a known
type 3 glyph b. For each unresolved glyph x use four repetitions of
b,b,x,x. The join counts are 7,4,3 for types 1,2,7 respectively, with
no overlap in either law. Among five unknowns the counts are 1,2,2
because the anchor consumes a type 1. Infer the remainder once only
one type is left. Total cost is at most 4+17+4+4 = 29. Both structural
bounds apply to every shuffle. The largest cost of 29 is attained in
the synthetic regression tests.

## Reaching the primary ceiling with the specified head

The next argument justifies using only legal purchases to control the
least-squares rounding error. Center the weight count as z = b−n/2.
This is an invertible change of basis. The z column is orthogonal to
both n and j. Only the two openings and the two extreme anchor words
have nonzero z, in canceling pairs. Its squared norm is 257/2.

Work in eighths of a pixel. A measurement of ideal width u/8 has
rounding error r(u) = 8 floor((u+4)/8)−u in these units. The two
extreme anchor words have identical rounding error. Set p=r(A),
q=r(A+B). The fitted z coefficient has error (q−p)/257. Use K,U,V
for sums of n²,nj,j² and H,T for sums of nr,jr. The two remaining
coefficient errors are

    D = KV−U²
    dx = (VH−UT)/D
    dj = (KT−UH)/D.

The determinant is positive when any joined row is present because
the commissioning observations have j=0. In the no-join case use
dx=H/K and dj=0, consistent with the minimum norm solution. All
remaining purchases have 16 glyphs and eight bold settings. Try each
number t of fillers at a chosen join count j, with the rest at zero.
Every desired count 0…15 for Touch and Repeat or 0…8 for Fuse can be
realized by a run followed by a nonjoining suffix. The instrument
checks each generated word's counts. The instrument evaluates the designs
locally and spends exactly the remaining budget on the selected one.

For a fresh line of length n≤48, |z|≤24 and 0≤j≤nL/48, with L=47 for
Touch and Repeat, 24 for Fuse and zero otherwise. The absolute error
in eighths of a pixel is therefore bounded by

    max(|48 dx|, |48 dx + L dj|) + 24 |q−p|/257.

Choose the smallest bound by integer cross multiplication. The certificate
checks that some admissible filler design always makes this bound at most
7.5, or 15/16 of a pixel. It enumerates multisets of length-16 join counts
from both scan tables, the calibration branches and every balance outcome.
The only other rows are the two openings and a possible length-two tie
probe. For each multiset it checks all 17 values of C and all 64 joint
residue pairs of A,B modulo eight. This suffices since rounding errors
depend only on these residues. The test covers 309 Touch shapes, 237
Fuse shapes and one each for Repeat, Keep and Flip. It uses signed
64-bit integer inequalities, with the largest cross products below
10¹³ from n≤16, j≤15, |r|≤4 and 32 rows. Some included combinations
may be redundant. This is a finite bound, independent of sampling.

A real error below one pixel implies at most a one-pixel difference
between the two rounded integers. The 1/16 margin accommodates the
specified half-tie stabilization. The certificate is mathematical.
Floating-point least squares is checked on the 40 supplied cases.
The reader verifies the executable count semantics and head directly.
It does not certify a D01 compiler, a frozen 16 reconstruction or
perfect exact-pixel performance.

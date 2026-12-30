# A six-request constructive upper bound

This is a conventional identification policy for the specified ledger
family. It uses the declared semantics and exact replies. No commissioning
data, draw, random tape, database, trained weights or privileged
recipient input enters the policy. The public entry point
`interrogate.identify(ask)` passes one complete 12-row tape at a time
to its callback and returns the rule tuple. A new request starts empty.
The policy never branches on the response to an unfinished request.

| Family | Requests | Symbols | Replies | Total after eight commissioning requests |
| --- | ---: | ---: | ---: | ---: |
| Controls | 2 | 384 | 24 | 10 |
| Status | 5 | 960 | 60 | 13 |
| Balance | 6 | 1,152 | 72 | 14 |

The construction leaves at least two purchases before the 16-request
freeze. It bounds the room for improvement over an affordable solver
that has this interface. It does not show that a particular random
schedule, supplied enumerator, compiler or implementation is exact.

## What commissioning hides

When all handles on a row agree, each enabled link maps one key to
itself. The latest such link is still an identity, even if the key
changes across rows. Report, query and reset selectors also become
indistinguishable. Only the ordered pair of flags g,w remains relevant
to status, and only g,w,u remains relevant to balance.

Over the whole domain of such commissioning tapes this leaves exactly
42 + 210 + 9 = 261 different response functions. The upper bound
follows from eliminating the irrelevant roles. The first two requests
below distinguish the controls, the status pair and the balance pair
g,w. For balance, use a separate all-key-zero request with the first
three accounting rows followed by zeros to read u. These are lawful
commissioning requests, proving the reverse bound. The test counts
the 261 signatures including all seven wires. An arbitrary sample of
eight imports can distinguish fewer.

For a concrete separating request, use zero F0 throughout. Raise only
g,w in row 1. Set K[p] to one there and all other handles to zero.
Row 2 has all handles zero, row 3 all one. Both have no flags. Pad
with zeros. The first three replies are 0,1,0 in the specified order
and 0,0,1 after swapping p and b. There is one positive report or
deposit, and no alias. A balance reset at that deposit includes the
deposit. Both twins give different labels on identical F0 states, so no
two-entry head on F0 can fit either tape. Even the first two rows of
the all-key-zero counterpart force a 0,1 collision on commissioning.

A fixed plan can expose every pair of handle columns yet miss the
swap forever. Keep row 1 of the last example at all keys zero. On
the next three rows put the three successive binary digits of each
column index in that column, raising no flags. Pad with zeros. The
eight column traces differ, but the only write used equal p,b values.
Both twins therefore answer alike. Repetitions or further variations
on these nonwriting rows cannot break the equivalence.

## How the decoder works

All omitted fields, padding and F0 are zero except for F0 on the last
row of request two. All binary codes below use the least significant
bit first. A read with no enabled operations leaves the ledger alone.
A marker means a positive entry with no link. It raises g,w for status
and w alone for balance. A cell read at a row precedes all operations
of that row.

1. **First flag sweep.** Use key zero throughout. Alternate singleton
   flag j and all seven flags for j from 1 through 6. Invert gives all
   ones. A wire gives ones on all even rows and its column's singleton
   pulse, with no pulse for column 7. Otherwise, row 3 separates status
   (one) from balance or keep (zero). A status singleton cannot set
   a positive report because g and w differ. After each all-flag row
   status equals one. Among even rows 4 through 12 a drop identifies
   g in 2 through 6. Without a drop g is 1 or 7. For balance each
   all-flag row resets to zero, so a positive even reply identifies w.
   No positive leaves w=7 or keep.
2. **Refinement.** Still use key zero. For status, issue all flags,
   then singleton 1. Row 3 distinguishes g=1 from g=7 if needed.
   In rows 3 through 5 hold all original g candidates high and encode
   the other columns by their consecutive indices starting at zero.
   Read rows 4 through 6 to recover w. Code 7 can only mean the other
   member of the original two-way ambiguity. For provisional balance,
   grant twice using w alone. A zero at row 2 means keep. Otherwise
   the sum is now two. Sweep the first five other flags singly. Only
   u can subtract and only once, so the first nonpositive reading
   identifies g, defaulting to the omitted sixth option. The last
   F0 pulse exposes the second input state for keep and invert.
3. **Query and report columns.** Mark key 1 and read three rows whose
   handle values encode their column indices. Their replies give q.
   For each bit position, write a marker whose handles with that bit
   set use a new key, respectively 0, 2, 3. Other handles still use 1.
   Follow the write by a uniform read of that new key. It is positive
   exactly when b has the bit set. No answer within this tape is needed
   to prepare its later rows.
4. **Balance only.** On three all-zero-key rows raise g,w and binary
   codes for the five remaining flag columns. Each reset includes the
   current contribution, so the next replies are one minus the bits of
   u's index. Row 4 reads the final bit at K[q]=0 while marking
   key 1 at b. Mark 2 and 3 on rows 5 and 6. For j from zero to two,
   raise g alone with handles equal to j+1 on columns carrying bit j
   and zero elsewhere. Follow by a uniform read of j+1. A drop means
   that bit of c is set. Earlier tests used disjoint positive keys.
5. **Link columns.** Mark key 1. Of the six columns other than q,b,
   visit the first five in order. Each visit sets only the tested
   candidate handle high among these six. Raise every possible f and
   no known report, reset or accounting flag. Read addresses zero and
   one after the visit, overlapping each read of one with the next
   visit by setting its independent K[q] to one. Twelve rows suffice.
   The only possible write of 0 to 1 occurs at a, so the first rise
   at address zero identifies a. The only write of 1 to 0 occurs at
   p, so the first drop at address one identifies p. Other writes
   are 0 to 0. A later overwrite cannot erase an observed first event.
   The missing event, if any, belongs to the sixth column.
6. **Link enable.** Mark key 1. Set K[p] to zero and K[a] to one
   while trying each remaining possible flag except the last singly.
   Follow each trial with a silent read of zero. The first positive
   identifies f, with the last option inferred if no link appeared.

Status necessarily produces both output labels in the first sweep and
balance in the second. A wire produces both in the first sweep.
Keep and invert see both F0 values. Thus an exact encoding also gives
the majority head evidence for both states, independent of padding
or additional consistent observations.

## Why the finite checks cover the product

The two blocks in `proof()` vary all flag permutations at one key
assignment and all key permutations at one flag assignment. Two
marginal sweeps alone would be insufficient. The reason they suffice
here is that each stage eliminates its dependence on the complementary
unknowns, conditional on the earlier decoded roles.

* In requests 1 and 2 every address, including any alias source and
  target, is zero. Even when f is enabled, link updates are identities.
  The derivation of all flag signals therefore holds for every key
  tuple.
* Request 3 activates exactly the known marker roles. Since f is
  distinct and u is off, no mapping, reset of a balance or subtraction
  can intervene. Its state evolution depends only on q,b.
* The first three rows of request 4 can raise the still unknown f.
  Every such write is 0 to 0 and produces an identity before the next
  measurement. All subsequent rows have f off. From row 4 onward only
  w, g or no flag is on, hence the unknown u cannot contribute. The
  overlap on row 4 uses q distinct from b. Query, report and reset
  positions can now vary freely without changing the u measurement.
* The marker at the start of each of the last two requests cannot
  enable f. Subsequent write trials in the link-column request always
  include f and exclude all state-changing flag roles other than f.
  For balance even when c is the tested handle, g remains off.
  Consequently only the ordered locations of p,a among the six tested
  positions matter. In the final request the roles p,a are already
  known, so every enabled link is the same 0 to 1 update regardless
  of the physical column names. Other trials have no effect.

Induction now gives the same decoding for the Cartesian product of
legal roles. The proof treats idle column names as irrelevant.
There are 8P4 × 7P3 = 352,800 status assignments, 8P5 × 7P4 =
5,644,800 balance assignments and nine controls. If two gave the same
response function on every legal tape the deterministic buyer would
follow the same path and return the same tuple, contradicting exact
decoding. Thus 5,997,609 distinct raw behaviors are available. Keep
and invert can share one representation under a refitted polarity.

The finite role checks use a literal prefix evaluator and deterministic
synthetic fixtures. They do not read pilot outcomes. From the directory
containing the files, run the following.

```sh
python test_interrogate.py
python interrogate.py | cmp - interrogate.json
```

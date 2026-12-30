# D09 • nondestructive strip inspection

The routing study revealed enough of each sorting stage for
conventional inversion to solve every active trial. Here a scanning
probe reports one integrated count. It never shows a spatial trace.
Can experience teach a solver to preserve alternative local explanations
for an aggregate measurement, then turn them into a reusable distinction
when an apparently identical sensor starts to merge adjacent pulses?
This is an exploratory local simulation. No physical validation.

## Protocol

There are 16 columns and 12 heights. A token 12*x+y addresses
column x in 0..15 and height y in 0..11. Token 192 blanks the
beam for a step. Each paid request is a word of exactly 32 tokens.
Repetition, blanking and arbitrary jumps are legal. Reset before
each request. One response at the end. A blank always misses.

A band is a list of 16 center heights. Each start is uniform in
0..11, each proposal adds -1, 0 or 1 with equal probability, then
clips into 0..11. Draw two independent bands. The material covers
a site when its height is within one of either center in that
column. Count overlapping bands only once. Crossings and completely
hidden sections are legal. No edge or point label goes to a solver.

* Dose sums hits. Recovery counts runs of consecutive hits, including
  one at the start when applicable. A miss ends a run. The two share
  identical material in each group. Prior odds equal.
* Original is a straight band with center 5, dose. Code reverses just
  this reading by 64 minus the answer. The only fitted head is a single
  polarity bit calibrated by a completely blank first word. Protect the
  original if compatible. Score the unprotected solution separately.
* Use a graph specification `[first,second,mode]` with two center lists
  and mode 0 for dose or 1 for recovery. Repeat a center list for a
  single band. Expose normalized `[[word,answer], ...]` only to fits.
  No generator secrets, group numbers or evaluation words. Independent
  pooled competitors have the entire prior and all ordered purchases.
  The source does not require the deployed graph to be a physical band.
* Groups 0..7 use Python Random(47218060+h) and draw both walks
  sequentially by randrange(12), then 15 times randrange(3)-1.
  Pair the two changes and unchanged controls. Use separate streams
  seeded by `strip/{h}/{name}`. First a blank word, then seven
  independent words of 16 uniform sites each followed by a blank.
  Next eight questions chosen before freezing. Finally 16 uniform
  words of 32 independent sites. The passive buyer also uses
  independent uniform site words for its eight purchases.
* Primary score is exact integrated count on 512 fresh words of 48
  independent uniform sites, no blanks. Report absolute error, and
  separately test 512 longer structured scans of 48 sites consisting
  of three independent passes on columns 0..15 with heights drawn
  by the band walk. Every arm answers every word under both fits.
  Count unresolved searches and keep every draw. A useful gain is
  at least two additional exact readings per hundred over no growth.
  Resets, symbols, responses, work and storage are distinct costs.

## Feasibility before learning

Keep both an exact bounded search with witnesses where feasible and
a conventional posterior fit with the known walk prior. Require an
executable D01 reference for both modes. Test acquisition, ambiguity,
cold restart, actual fit and correctness on unseen scans separately.
At 16 freeze one graph, refit the polarity from zero both then and at
32, and compare with separate unrestricted fresh fits including all 32
observations. No superiority claim on this pilot or from beating only
a prescribed compute schedule. Expose the old model, a fixed single-band
library, random search and a flexible nonphysical reconstruction.

If solvable without saturation, practice on simpler materials and
hold out the composition of two independently moving bands. The
learning target is the utility of competing local explanations
for later counts after a change of probe history. Use real training
replies only. Test against conventional smoothing, the best pooled
structural fit and the same learned prior with a fresh start. Reserve
groups 100 onward for new development and change the actual learning
algorithm on failure. The full gate, harm and transfer criteria stand.

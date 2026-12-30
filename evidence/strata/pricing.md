# Measurement valuation schedule

[Design](design.md). Practice uses eight histories, each with 1,000
independently sampled public openings, with repeats possible.
Call a lesson the opening, predicted bank, proposals, independent
conditional draws, answers and future words. The conditioning event
is the vector of measured responses to one to five random questions.
Use exact conditioning with replacement under the single-band prior.
The sampler for training copies is a supplied simulator. It handles
world states internally and supplies only scalar answers for the
return. It makes no claim to physically clone a field instrument.

For each conditional bank of 16, 32, 64 or 96 samples, represent 32
initial offers by 12 question properties, conditional and unconditional
reply statistics on 16 simulated goals and five moments of predictions
or weights. Use two elite offers each by entropy and projected utility
with and without the fixed second probe. Make 16 additional grouped
edits according to marginal disagreement. A separate set of 128
conditional draws answers the 48 competing questions, the blank,
the companion and 16 fresh goals. Recheck the full opening. Count
every copy and every probe including repeats. Responses to the
training goals reward a single atom per bin under the [empirical
utility](value.md). The target with a companion subtracts the value
of the companion alone. Differences between competing offers cancel
this common subtraction. A negative value is possible because the
eligible medoid also changes with the observed bin.

Fit a shared width-64 feedforward network, one output per horizon.
Use mean squared prediction error and mean squared error of all
ordered paired differences with equal weights. For controls mask
all except the first 12 question properties or circularly rotate
the measured return pairs by an independently drawn nonzero shift
within a lesson. Start all three copies identically. Train one block
of 100 lessons at a time, eight passes in shuffled batches of 20,
AdamW step size 0.004, norm clipping at one. Retain step 0 and the
states at 100 and 1,000 lessons. At each new block discard old
episodes from the input. No optimizing on the assessment stream.
Keep all weights and optimizer data local. The logged commitments
allow replay from a clean start.

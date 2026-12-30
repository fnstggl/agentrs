# What does one mistaken terminal prediction tell us?

Use the same artificial stress mechanisms as [the capacity check](relative.md).
This is a method diagnostic. No trained prior, held-out capability claim,
gate decision or donor outcomes for use in a later campaign. The submitted
algorithm must receive only an alphabet size, number of terminals, a paid
reset-and-read interface, and a public stream of unlabelled probes.
One nonempty word on one terminal costs one reset, its length in events
and one scalar response. A full vector costs one such call per terminal.
Cache only identical queries within a run. Charge attempts and keep
failures. Cap fresh scalar calls at 65,536 and primitive events at 2^22.
Each submitted word can have at most 256 events.

## Procedure to test

A current test q denotes the answer after any prefix followed by q.
Measure each proposed test at reset for all terminals. The full
signature also contains a sparse set of measurements indexed by pairs
(history, terminal), initially empty. Group tests if their measured
columns agree everywhere up to one common complement. If the history
never changes the answer for its own terminal, use a literal. Otherwise
keep a new test unless its signature is represented. Preserve discovered
test words during refinement. Close the set by prepending letters.

Follow a mistaken prediction back through the proposed computation.
Each step replaces the remainder of a word with a test and possibly
reverses the reply. The two endpoints are a purchased observation and a
disagreeing prediction. Bisect, buying one scalar reading for each new
interior point as needed. Adjacent disagreeing endpoints refute one
specific literal or signed copy. Add just that history and terminal as
a discriminator. Recompute all rules. This is related to classical
automata learning with counterexample decomposition on reversed words.

Each refutation forces a nonconstant test different from all the old
ones even up to sign. Old distinctions persist as the measurement set
grows. Verify an increase after every successful repair. A finite
probe set does not establish all-word equivalence. Compare

* the sparse rule above, also buying the full vector for each added
  history as a control and adding every nonempty proper prefix of the
  mistaken word for the mistaken terminal as a second control
* nonadaptive empirical closure as in the older single-instrument
  [source inference](../lab/predictive.py), generalized to the same
  multi-terminal output and limits. Use 8, 32 or 96 fixed probe
  histories in addition to reset
* conventional independent forward induction by terminal with both
  shared vector and scalar purchases. Allow both flat and predictive
  representations when composing the inferred models.

## Comparisons

Test addressed 3 through 16, broadcast 3 through 7, 8, 12, 15 and 16,
and the three-event reverse family 2 through 8. Add 16 generic families
of three binary instruments on three letters, with two to five states
per instrument. Uniform independent destination and label draws using
Python Random(73129), in order of family, instrument, table then labels,
size 2 + family index modulo four. Use all results including capacity
and identification failures. All procedures receive the same 128 words
sampled independently with lengths uniform 1 through 64 and independent
uniform letters from Python Random(73210). Active procedures may use
these for paid validation. The fixed procedures use the first indicated
number as contexts. Revisit old observations after each change.
Probes are public actions. No test responses are free.

Evaluate only after acquisition. For each terminal decode the emitted
tag by the measured reset value of a representative for that slot.
Check the actual graph against its inferred calibration on every
positive-length input, reporting a separating word if wrong. Keep
separate training access, graph size, success and cost conditional on
solving. A direct supplied program with complete mechanism knowledge
and the exact alternatives compiler remain engineering ceilings.
Evidence usage on one stress mechanism cannot establish total
efficiency. A failure to discriminate from the purchased words, a
generalization error despite perfect fit, a register overflow and a
failed measurement budget are different outcomes.

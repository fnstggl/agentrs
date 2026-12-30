# Matched wirings: do eight more labels change the graph for the better? (`wirings.py run/read`, public set `WIRE2.npz`; written 12:57 UTC 2026-12-30, before the run; three pairs were run once to see that the program works)

**Set.** 59 pairs with the same first eight labels: 33 wired otherwise, 26 null pairs (both sides the same). 34 families. Answers are in the public file, so this is practice, not a sealed test.

**Question.** After eight labels both sides must get the same forecast. Labels 9 to 16 tell the wirings apart. Does a graph locked at 16 beat the graph locked at 8 when *both* are read with the same 16 and 32 labels, and does it matter whether the learner starts its search anew or goes on from what it held?

**Two explanations of a poor use of further labels.**
- *(a) What was held binds:* the right graph is not among the twelve kept at eight labels, and single steps do not reach it. Then searching anew beats going on, on pairs wired otherwise, and not on null pairs.
- *(b) The evidence is too thin or the language cannot say the law:* then both are alike and the graph locked at 16 is no nearer to its own wiring than to the twin's.

**Falsifier.** On pairs wired otherwise, own: locked at 16 over locked at 8, read with 16: lower bound at or below zero. Then the learner makes no shown use of the eight labels for its graph.

**Rivals with the same reader:** languages from alien finds, a person's, untaught curves, and the fixed list of 1,260 programs (review R000104). Languages of the fold that never met the family; families outside volume I use fold 0, whose finds are all from volume I.

**My expectation.** Graph changed for the better: yes, about +.15 read with 16. Anew over going on: +.02 to +.06, interval open. Own over the fixed list: yes. Own over alien: not shown.

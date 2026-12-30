# What a perfect source score concealed

[Algorithm](lab/logic_basis.py) · [Fixture and failed refit](test_logic_basis.py) · [Complete graphs and counters](logic_witness.json) · [Counterexample](lab/logic_witness.py)

A separate engineering test following the fixed edit language limitation. No G2 credit. There is no third rack panel.

The learner observes the terminal bit of a resettable device, with four opaque actions. It stores the predicted answers to selected future tests as recurrent coordinates. When two histories appear identical but require different future updates, it adds the test separating the most such pairs. For each update it seeks the smallest set of current bits separating all pairs of observations with different outcomes. It requires observed witnesses for every local truth-table entry. It compiles these learned local functions into shared comparisons, selections and simultaneous writes. The source includes a four-input dependency. Neither input IDs, number of registers nor a list of gate functions is given. Sparse deterministic Boolean dependencies and a degree limit of four are assumed. Finite samples can still support wrong closures.

The initial fitted graph matched the device on all words by a reachable-state proof. A test requiring six sensor transfers then **failed**. Five worked at both 16 and 32 new readings. The sixth was impossible for the allowed fresh signed-register readout, even with unlimited observations. The graph stored the parity of bits 1, 3 and 5 where a future task wanted bit 5 alone (numbering from zero). No information was missing.

I added reversible coordinate search after this failure. It proposes a new coordinate from an existing next-bit computation, proves invertibility over every binary state, rewrites every transition under the new coordinates, and accepts only a smaller sum of local truth tables. No further measurements or recipient answers enter the search. On the same fixture one change reduced table entries from 108 to 72, VM nodes from 60 to 52, and serialized bytes from 1066 to 910. All six refits now pass at both caps. The old failure stays in the tests.

**Falsifier.** The relabeling made one target easy and another hard. Among all 63 nonempty parity sensors, each representation offers exactly six directly. The old basis gives mask 42 for free, the new one mask 32 instead. Both support all 63 with a parity decoder. Thus the improvement depends on future task frequencies and the readout budget. It is not evidence that shorter code always transfers better. Source cost was 6425 terminal readings and 132676 actions. The exact search scales exponentially. The implementation is for small systems. No efficiency, novelty outside this language, or separate learner promotion claim.

Run from evidence with python -m unittest test_logic_basis and python -m lab.logic_witness | cmp - logic_witness.json.

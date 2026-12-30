# Original archive recovered. Second screen still fails G2.

The workspace returned after decision2.md. finaldata00.txt through
finaldata05.txt are the **original** compressed transcripts. They unpack
to 2627021 bytes identical to the four local streams in start-seed order
(676920, 643350, 646374, 660377 bytes). All 40 records, 64 sides and 2624
grades are present. second.txt matches reported.txt byte for byte.
No deployment data were regenerated or selected to recover this archive.

Compared local source and parameters with the freeze at
7c3d692ae98f6c39beb0d7d5bf73e29be1e2b00f including lab/graph.py.
Rechecked the following outputs byte for byte on the original archive
(Python 3.12.16 and NumPy 2.3.5, one BLAS thread).

    python -B outcome.py finaldata | cmp second.txt -
    python -B crossed.py | cmp crossed.txt -
    python -B ambiguity.py | cmp ambiguity.txt -
    python -B scope.py finaldata | cmp scope2.txt -

missing.txt preserves the earlier import failure. scope2.txt compares
the generated and exhaustive banks against held questions. ambiguity.txt
also requires correct late responses and reports the oracle head bound.
crossed.txt swaps only the locked graph, with fresh fits on the original
side. These checks are same-author. The proxy remains retired.

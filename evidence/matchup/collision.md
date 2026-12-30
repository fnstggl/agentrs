# Correction before aggregating the extension simulation

The design assumption of 64 distinct opening hashes failed. Before
any simulation results were read, an independent reviewer detected
two pairs of exactly equal design transcripts. Hash prefixes
7971a7bfcc and 9d3d973419 each appear twice, including identical
continuation inputs. An independent count reproduced this finding.
The pilot still has sixteen unique openings.

Retain every row with equal weight, including both members of both
pairs. Keep all random draws, with no changes to the sampler, designs,
estimator, fitting or number of queries. The simulation uses the
same random tape at a shared prefix. Count a block of multiplicity
m with sensitivity m/k times the one-block sensitivity. Thus replace
k in the concentration radius by k² divided by the sum of squared
multiplicities. In the design sample that is 4096/68, about 60.24.
Check that the results agree within each exact duplicate. The
resulting radius is wider. No population weight or independent
scientific unit is added by the repetition.

This is also a concrete instance of shared evidence across the two
structural classes. At such an opening no recipient-local learner
can tell the two actual laws apart from their paid evidence.

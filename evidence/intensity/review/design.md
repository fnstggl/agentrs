# Local covariance design

This is a supplied conventional buyer. It has no access to a device name,
draw key, private coefficients, future goals or outcome table. Only
design(ask) is used in the study. It returns diagnostics after issuing 32
orders. Its author conducted the fixture tests below.

After the two required openings, six orders come from three independent
signed and permuted 16-row Walsh blocks. Within each block the twelve
input columns are orthogonal. At 8, 12, 16 and 24 orders the procedure
fits two effective axes under 19 possible layout and delay combinations.
It uses the silent readings to estimate display direction, two spectral
starts and four random ones, then 14 damped local iterations per start.
The fitted axes absorb the gain magnitudes. The four lowest residual
models receive tempered weights with a small fixed floor.

Each discretionary choice after the eight initial orders compares 224
candidate words. A quarter are uniform. The rest perturb the signs of one
of the estimated axes and sometimes link signs along its proposed delay.
The score is the log determinant of an eight-dimensional covariance
relative to unit noise. It combines between-model prediction differences
and within-model linearized uncertainty from the signal derivatives.
Between refits the chosen Jacobian updates each precision matrix.
Replies only enter at the stated batch boundaries. The weights and local
precision are heuristics. No posterior optimality is assumed.

The buyer evaluates 5,376 candidate words after the initialization, with
456 fit starts and 6,384 local iterations. Nine disjoint synthetic cases
exercised opening prices, the order domain and orthogonal coverage.
The largest observed buyer time was 0.663 CPU seconds and the whole
fixture process peaked below 64 MiB. Every case selected the correct
memory type and delay combination at all four buyer updates. The three
synthetic pairs of lags were sorted, so this smoke test does not cover
all signed path orders. Extra continuous refits on those fixtures are
diagnostics only. They are outside the charged buyer and do not export
an eligible program. Replay with one numerical thread from the evidence
directory using

    python -B -m intensity.review.design_fixture

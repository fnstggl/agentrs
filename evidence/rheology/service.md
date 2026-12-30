# Does retaining learned state pay for itself?

Timing diagnostic only. Serve real prefixes 4, 8, 16 and 32, then a
separate one-request run at 32. Input is each of the 32 primary buyer
transcripts as delivered. Include all control cases. Serve independent
batches of eight previously unseen length-10 and eight length-14 commands
per request. Compute predictions on a compiled D01 program, with a
new scalar readout on the current paid prefix at every deadline. Quality
is the fraction of predictions within 20 divisions. A missed request
counts as zero. Allow two CPU seconds for the entire service stream
per method and case, one million bytes of retained numerical state plus
the model, ten million operator-word proposals and the same acquisitions.

Use the first revised mechanism for the retention test. The second
revision only changes search ordering, does not retain its search tree,
and receives no timing credit from this test. Carry neural event state
and the design rows forward, or use an ordinary memo of recurrent
prefix evaluations. Compare also removal of only the recurrent state,
direct cold vectorized evaluation, conventional separate sparse fits
with reusable rows and an incremental ridge solver maintaining an
observation Gram matrix. Do not force an optimizer to do the work
of the inquiry policy a second time. This service starts after the
common inquiry. Every method receives only currently available rows.
Use one CPU thread and permute the service order. Include model loading
once per stream, bytes, projection, compilation, refitting, rejection
and output generation. Count common investigation, training, auditor,
process startup and diagnostic reruns separately. Measure CPU and wall,
record process peak and numeric cache storage. No overall cost claim.

A useful gain requires at least 10% cumulative CPU reduction over every
equal-quality alternative plus simultaneous support for no worse than
one percentage point quality loss at each deadline and removal of
the gain without neural state. Pair by the eight original groups,
report separate multi and final workloads. Persistent state and a
generic memo can perform the very same neural arithmetic. Treat a
generic cache explanation as lack of support for a specifically learned
retention advantage. Never promote on time.

Byte-for-byte copies of proposals/H2/proto/exp_{facts,saturation,drift,persist}.py with exactly two lines changed
(shown by `diff` in REPRO-1_H2.md): `_HERE` points at the builder's proto directory (so `slotmem.py`, `tracker.py`,
`baselines.py` are imported from the builder, unmodified) and `RES` is redirected to $REPRO_OUT so the builder's
results/ directory is never written. Persistence scratch goes to $H2_SCRATCH.

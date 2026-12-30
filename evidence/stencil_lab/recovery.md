# Recovery of draw e67ecc18faffbc4588f1ac0b08de4f8146d95510

After disconnect, the complete original artifact contained a setup
line and 12 cases. Part 1 preserves it byte for byte. All twelve passed
audit.verify before continuation. Every draw source file, lab/graph.py,
lab/merge_writer.py and the saved weights were compared to the freeze.
The connection previously dropped after observing nine lines of data.
No changes were made to the methods, inputs, cutoffs or scoring.

The first resume wrote and synced case 13 before an audit exception.
verify expects JSON lists but got tuples from the in-memory graph
(TypeError at audit.py:27). Part 2 preserves this output. The sole fix
to resume.py was to give the audit the serialized data by replacing
verify(row) with verify(json.loads(json.dumps(row))) for its progress
report. The recovered 13 cases then passed prefix verification and
part 3 continued from the next index. No case was dropped or resampled.

The first two shards are xz-compressed, then base64. SHA256 after decoding

* part1.xz.b64 0026b32619dfed3d65fcd40033ed0e3b8f538dfc8f0233565a8af0c438059621
* part2.xz.b64 dfd99edeff0731a2b11342d41ae7006eeeac1370164d9823e0e1aa22b509562d

The internal second scorer reconstructs pixels and labels directly and
fits and scores from the wiring, checking compiler identity separately.
It is not external sign-off. The influence calculation is post-registration
diagnosis only. The original penalties, vetoes and intervention stand.

# Pilot veto • cascaded filters

The specialized pooled restart in search.py produced 8192/8192 correct
held-out pixels across the two structural classes at 32. It used the known
language, regressed responses on pixels and proposed decompositions of the
resulting offset pattern as a sum of two smaller sets. A single exchanged
connection could then improve the fit. The search evaluated the nonlinear
candidates on training data. Translation of one layer compensated by the
opposite translation of another can give exactly the same function.

At 16, it perfectly fitted 28/32 structural pipelines, scoring 8030/8192
on new pixels. Its graph held through 32 never corrected those errors.
A bigger syntactic library does not imply a hard search problem. Reversing
the true footprints lost 1450/8192 decisions at 16 even though the linearized
offset sets agree. This is an engineered inference result. Retire these
cascades. Do not train the learner on these outcomes.

    python -m stencil_lab.screen > /tmp/pixels.jsonl
    python -m stencil_lab.report /tmp/pixels.jsonl
    base64 -d stencil_lab/pilot.xz.b64 | xz -dc > /tmp/recorded.jsonl
    python -m stencil_lab.report /tmp/recorded.jsonl | diff - stencil_lab/pilot.json

Use one OpenBLAS thread. The CPU field is local solver time, excluded from
exact comparison on regeneration. Refer to plan.md for counts and scope.

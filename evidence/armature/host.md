# Evaluator for the crossed-drive arm

The evaluator calls `host.answer(program, offset, tape)` once per reset.
It returns a fresh three-integer position at rest and another after
each pulse. The observation stream contains only those positions.
Programs, offsets, implementation and validation remain on the
evaluator side. This local function does not itself isolate processes.

All inputs are lists. The chain contains one to six links in
root-to-tip order. A link is `[axis, vector, drives, play]`. Signed
axes ±1, ±2 and ±3 name local x, y and z. A positive pulse on a positive
axis gives a right-handed quarter turn. A negative axis reverses that
rotation. Link displacements have three components in −4 through 4.
Each sorted drive list contains one or two distinct indices in 0
through 5. Play takes the value zero or one. The fixed world offset
has three components in −10 through 10. The tape contains 1–24
commands. Fields require built-in integers. Malformed inputs raise
`ValueError` before any position is returned.

Commands 0 through 5 advance their named motor. Commands 6 through 11
reverse the corresponding motor indexed six lower. Every connected
joint receives the same signed pulse. Each joint begins at zero with
no prior pulse direction. If play is enabled, the first pulse opposite
to the previous driven pulse changes the remembered direction without
changing the angle. A second pulse in the new direction rotates.
Unrelated inputs preserve both variables. Shared drives can therefore
rotate one joint while taking up slack in another.

The host stores world orientations as three signed unit columns.
For a positive turn about a local axis the next two columns in cyclic
order change from `u, v` to `v, −u`. Repeated application modulo four
gives the exact signed rotation. At each link the updated basis
multiplies that link's translation. With world offset d, link vectors
v and local rotations R, the tip equals

```text
d + R₀ v₀ + R₀ R₁ v₁ + … + R₀ … Rₙ vₙ
```

Each coordinate is an integer with absolute value at most 34.
Only local call state is used. No random draws, learned model,
compiler or instruction interpreter enter this calculation.

From `evidence/` run `python -m unittest armature.test_host`.
Fixed fixtures cover the six axis signs, noncommuting frames, repeated
reversals, multiple motors, separate direction histories, periodicity,
reset, returned storage and input boundaries. A second calculation
reconstructs every prefix of one 24-command chain from tip to root,
using vector projection and cross products.

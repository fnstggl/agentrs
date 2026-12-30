# D01 deployment of articulated chains

From the evidence directory, run `python -m unittest armature.test_compile`.

```python
from armature.compile import build, unpack
from lab.graph import Program

machine = Program.load(build(links).dump())
positions = [unpack(y) for y in machine.run(list(tape)+[12])]
```

Each of 1 through 6 links is a list containing a signed axis (±1, ±2,
±3 for x, y, z), a three-integer offset in −4 through 4, one or two
distinct motor indices as an increasing list, and integer play 0 or 1.
Motors are numbered 0 through 5. Pulse k advances motor k. Pulse k+6
requests the opposite direction. Token 12 reads without changing state.

The graph reads all angles before applying the pulse. Appending a read
returns the rest position followed by every post-command position.
Each call to `run` starts at rest. The D01 input limit leaves room for
4,095 commands plus the read. With play enabled, the first pulse after
a direction change sets the new direction without rotating. The first
pulse from rest rotates. A joint remembers its own most recent nonzero
drive across unrelated commands.

The compiler reuses the generic integer emitter. It adds offsets and
applies signed coordinate permutations from tip to root. D01 delayed
writes update all driven joints together. Only motor decoding and
angle wraparound use tables. No fitted readout enters the graph.
Each coordinate stays in −24 through 24. `pack` adds 32 to each
coordinate and stores x, y, z as successive base-64 digits.

Each link requires at most 27 nodes, two cells and 19 table entries.
With nine shared nodes the graph fits in 171 nodes, 12 cells and D01
validation charge 285. A six-link fixture reaches each bound and
serializes to 3,402 bytes. This byte count is specific to the fixture.
Tests independently multiply rotation matrices from root to tip on
every prefix and check all 117,649 valid coordinate triples. They
evaluate deployment given a chain. Inference of that chain is separate.

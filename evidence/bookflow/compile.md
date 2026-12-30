# D01 deployment of a bounded ledger computation

From the evidence directory, run `python -m unittest bookflow.test_compile`.

```python
from bookflow.compile import build, flatten
from lab.graph import Program

vm = Program.load(build(spec).dump())
bits = vm.run(flatten(rows))[15::16]
```

Each input row consists of eight integer keys in 0 through 3 followed
by eight binary flags. Call `flatten` on a complete tape of 1 through
24 rows. It checks length and row framing because the VM receives no
end marker. The graph checks token domains. Every run starts fresh.
Only the last token of each row emits a raw bit for downstream head
fitting. The other fifteen outputs are zero.

Supply a tuple or list. The simple forms are `('keep',)`, `('invert',)`
and `('wire', w)`. The two indexed forms are
`('status', q, p, a, b, f, g, w)` and
`('balance', q, p, a, b, c, f, g, w, u)`. Key roles are distinct indices
in 0 through 7. Flag roles are distinct indices in 1 through 7.

The emitter latches selected fields and uses the current input directly
for column 15. Two four-cell banks hold the identity-initialized route
and the zero-initialized data. The old route at key q selects one old
data cell. Output is disagreement with flag 0, using strict positivity
for balances. A flag f installs the mapping from p to a. For status, g
writes w at b. For balance, g clears c and the signed increment w minus
u applies at b, including when c and b coincide. All bank writes commit
at the row boundary after the read. The graph contains only D01 nodes
and initial integers. Tables implement the clock, token checks and
signed threshold. No fitted head or case information is serialized.

The tests compare against a literal backward scan for 56 rotations of
each indexed form, exercise both signed limits, and challenge field
types, timing, fresh runs and serialization. Across those rotations
the largest balance program uses 19 cells and 134 nodes, with D01
validation charge 225. This charge measures graph size. Each token
executes every node. The tests establish deployment behavior on the
checked inputs and do not evaluate how a learner selects specifications.

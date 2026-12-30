# Does the discovered update transfer?

See [prospective plan](receiver_plan.md), [aggregate](transfer_result.json)
and [evidence](transfer.xz.b64). Development diagnostic. No promotion.

Each deployment resets all state. Only the local register transfer matrix
is carried into a newly constructed circuit. No graph for port assignments,
output labels, responses, or posterior weights transfer. Use a counterfactual
twin of practice in which only answer 11 is flipped to reproduce the earlier
program. Both update laws and all assignments are available to a strong
independent inference control. Both candidate laws are supplied to the buyer.
It learns no choice rule. After one common calibration it spends the second
test on a synthesized distinction and the last six on routing. Every arm
receives those same eight replies. This measures the value of fixing the
program in advance against re-identification from a strong given library.

On 64 SQLite recipients with 32 fresh maps per condition, primary scores
exclude the eight specially designed questions per recipient.

| Correct / 8192 | Result |
|---|---:|
| Discovered transfer | 7314 |
| Register renaming or restoration | 7314 |
| Old transition in new routing, head refitted | 7171 |
| Old transition in new routing, intact head held fixed | 7289 |
| Independent two-law inference | 7314 |
| Known stack policy | 7314 |
| Delete sharing, retain local law | 5708 |

The fixed-head calculation is post-hoc. With a fresh head the cut costs
143 decisions. Holding the intact head fixed it costs only 25. The other
118 are the difference between the two head conditions, including their
interaction with the update. Four affected cases turned into constant
predictions after refitting. Across 512 constructed questions the intact
and renamed programs score 512, the fixed-head cut zero. Those questions
repeat the distinguishing relation under different token names. They
establish a mechanism in this language and carry no generalization credit.

All 64 actual recipients gave the very same artifact, head and output in
independent inference as in intact transfer. On 64 synthetic misleading
recipients, forcing transfer scored 7285 versus 7320 with a simple
consistency veto. The veto recovered the independent outputs on all 128
cases. One diagnostic test can expose this particular foil. The same
program was never shown to reject unseen forms of negative transfer.
Deleting sharing is an ablation of port binding, not a no-memory solution.
No advantage over the strongest independent rival. All-in compute, blinded
transfer, and learned proposal superiority remain open. Retire this source.

## Replay from evidence/

    python -m pool_lab.receiver > /tmp/recipients.jsonl
    python -m pool_lab.check_receiver /tmp/recipients.jsonl | diff - pool_lab/transfer_result.json
    base64 -d pool_lab/transfer.xz.b64 | xz -dc > /tmp/recorded.jsonl
    python -m pool_lab.check_receiver /tmp/recorded.jsonl | diff - pool_lab/transfer_result.json
    python -m unittest pool_lab.test_pool pool_lab.test_receiver

The internal reader reconstructs every saved output from event semantics
and fitted heads without importing the buyer. It replays SQLite and
independently implements the synthetic foil. Tests include removal of
the final receipt, reply corruption, restoration hash corruption, a
changed vote count and a changed forecast. No external review implied.

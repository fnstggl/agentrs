# Internal audit of slot transfer

The review starts from all 512 active donor records and paired historical
prefixes. It checks the four purchase commitments, ordered update hashes
and recorded charge arithmetic, reconstructs the final candidate bank
from the last logged memory, and recomputes the behavior-class vote and
selected donor script. It takes the acquisition policy's choices as input.
It does not independently regenerate that policy or train the editor.

Each recipient gets a new public source and 12 deterministic passive
questions. An independent host reader reconstructs the paid traces and
a separate scalar search reader rebuilds the three recipient updates
using the locally cached delayed checkpoint and its teaching hash.
The audit reconstructs the slate and directly solves the variable
equalities and inequalities for each candidate. It independently checks
the wrong-code rewrite, the index wrap for the next same-class donor,
and the opposite-class donor. For unchanged and relabeled recipients,
the misleading donor is always nested.

A match restricts the vote to existing local scripts. A failed match
uses the unrestricted local vote, exactly as deletion does. The vote
merges machines by behavior under paired inherited and fitted lamps,
then maximizes agreement on the fixed 96 public words. The reader
reconstructs the D03 edits and D01 program, lamp fit, deployment digest,
size, full nine-command hit count and all-word equivalence. Broad
enumeration is recomputed separately. The filtered rival shares its
eligibility code and is a diagnostic without independent approval.

## What the wire transmits

The nine bytes are three padded records with an opcode and two
references. Repeated old variables share an index in first-use order.
The new state always uses 9. A copy preserves its source slot and
the allocation event. Commands, initializers and lamps come from
the recipient. The wire cannot produce a script absent from the local
bank. A zero-filled wire matches the empty script only. It is distinct
from deletion, which passes no bytes. For an empty donor, the wrong
control leaves the code unchanged. For an isolated copy the control
replaces the entire instruction with an edge. Wire size alone cannot
ensure a comparable semantic perturbation.

An additional unregistered diagnostic passes just the three opcode
bytes, ignoring every cross-write binding. It uses the same local
slate, fallback and vote. Its score is reported separately from the
six registered transfer arms and four conventional controls.

## Findings

The ordered data, codes, votes, D01 bytes and scores reproduced on all
512 recipients. Every restored program reproduced intact. Across all
donors the 4,608 wire bytes contained 46 distinct templates. There were
257 empty donors and eight isolated copies. An unrelated same-class
donor gave the exact same code in 29 compound and 24 nested cases. The
misleading code coincided with intact once in each structural class.

| Recipient | Intact | Deleted | Wrong | Misleading | Next donor | Broad | Opcode only, post hoc |
|---|---:|---:|---:|---:|---:|---:|---:|
| Compound | 91.16642% | 90.71222% | 90.45157% | 90.20398% | 90.91625% | 92.06941% | 91.45488% |
| Nested | 87.69624% | 87.77157% | 87.35129% | 87.75816% | 87.53433% | 89.38093% | 87.53560% |

Intact matched a nonempty script in 38 compound and 32 nested cases.
It changed the deployed graph versus deletion in just 23 and 30.
Terminal accuracy rose for 16 compound and 15 nested recipients and
fell for 5 and 15. Intact beat deletion on the compound mean in all
eight groups. The three-byte vote matched in 87 and 90 cases and had
higher mean compound accuracy than intact. Broad enumeration beat intact
on both class means and in seven of eight groups for each class. The
observed compound gain over deletion cannot establish that slot
equalities are responsible. The comparison has no superiority result.

On both unchanged controls every arm retained the same graph. Exact
behavior held on 121 keep and 119 relabel cases. In each of the 16
misses a state was unobserved, so the fresh head used its zero default.
The matched donor code was empty on both control classes.

## Reading the audit record

Each block covers 128 recipients. Hits are out of 33,554,432. The
`paired` field contains intact minus comparator hits in each of eight
groups of 16. The number of matched recipients includes empty-template
matches. The field `live_binding` requires a nonempty matched script.
`same_as_deleted` and `same_as_intact` count equal graph digests.
The opcode diagnostic's `same_letters` counts identical matching sets
as the intact arm, since the latter is always a subset.

The recipient shared count covers search and candidate generation. Each
route additionally incurs its own terminal vote and script comparisons.
The audit keeps these separate.
Recipient search plus intact vote peaked at 1,845,092 recorded advances
and joint conventional enumeration at 6,825,833. The donor's purchase and live records
repeat the same update path. Subtract `donor_shared` once to price reuse
of that work, or keep both charges to include the replay. Neither total
contains discovery training or the original acquisition of the first 12
donor rows. No claim of matched total compute follows. CPU and wall time
remain process-reported. Hash and input checks cannot prove isolation.

## Reproduction

Run from `evidence/` with Python, NumPy, CPU PyTorch and the delayed
10,000-episode checkpoints used by the historical search review.
Single-thread process cost here was about 56 CPU seconds for the reader
and eight seconds for the five test groups.

```sh
set -o pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m morphism.review.port_review | cmp - morphism/review/port_review.json
python -m morphism.review.test_port_review
```

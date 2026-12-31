# Late evidence and a frozen-output bound

From the evidence root with the study's NumPy and CPU PyTorch builds, run

```
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest allot.review.test_late_check
python -B -m allot.review.late_check work/.cache/allot
python -B -m allot.review.late_ceiling
export ALLOT_CHALLENGE_LIB="$PWD/work/.cache/allot/challenge.so"
python -B -m allot.review.late_native
```

The last three scripts print the corresponding JSON receipts. The full replay needs
the trained six-epoch checkpoint `ep/trained-10000-6.pt` from
`python -m allot.ep_learn trained 10000` after preparing its practice inputs.
It checks that file's parameters against the archived training digest. Regenerated
snapshots suffice. The optional on-disk snapshot count will be zero if those
copies are absent. The last script requires the challenge library and repeats
four decisions through its original native code.

## Replay

The check combines the earlier independent order, profile, policy, locked
and written readers. It regenerates the two schedules, prices and legal
action counts for all 80 tapes. The twin pairs agree throughout the neutral
schedule. With the late schedule, the first differing replies in group order
are 27, 25, 27, 25, 31, 28, 31 and 25. Repeated requests make both laws count
all compatible slots. Repeated slots make Queue accept only the initial run of
compatible requests. Flexible counts every compatible request.

For each measured order the reader enumerates eight possible comparison
patterns, derives both count likelihoods, checks the static guard, and computes
the updates directly using PyTorch kernels and the frozen weight tensors.
It compares means, covariance and path digests, site arrays and serialized
snapshots, continuing the first 45 sites of each rule where required. All 720
profiles and 4,800 sweeps reproduce. There are 40 snapshots and 31 distinct
byte strings. Through 24 the two profiles coincide and equal mass picks the
first rule, Flexible. Withholding, neutral and replay retain this tie.
Exchanging only the final eight twin prices reproduces the opposite advance
branch exactly. Restoring the original evidence reproduces advance.

The public emitters supply bytes. A separate instruction interpreter and
assignment arithmetic check counts. Rational ridge fits verify predictions,
credits and absolute errors for all 800 grade views, plus all 120 rival grades.
The smallest late hit margin exceeds 0.00019. The check covers rival records,
operation identities, conditional static mass where numerically observable
and actual selected programs. Only group 197100's dynamic pair gets a shared
native repeat at both caps. No independent replay of the rival's complete
particle population, optimization of the trained network, or attestation of
historical costs or isolation is implied.

On the two changed laws, joint advancement yields 1,398 of 2,048 hits under
common calibration. Cold six and twelve sweeps yield 1,393 and 1,391.
The conventional rebuilt rival gets 1,373. Those small differences do not
isolate a material benefit from saved moments. Frozen yields 466 and
exchange 303. The large late effect includes rule separation. On Flexible
alone neutral even exceeds advance under both calibrations.

## Accounting

Each real 32-reading tape costs 394 actions, with 186 through 16 and 290
through 24. Replay duplicates 16 old prices including the empty one, reuses
15 nonempty blocks and changes the effective weighting. It buys no independent
replication. Suppression uses 24 for structure. Common calibration still sees
the true 32 on all branches except early. Neutral/common combines the other
eight neutral observations with true late calibration. On the changed twins
exchange/common likewise uses another world's suffix. With the matching
prefix shared, each amounts to 40 observation positions and 498 actions.
These are paired diagnostics outside a single 32-observation deployment.
Neutral/own uses a single neutral tape. Exchange/own is an intervention.

The published eligibility expression checks acquisition separately, including
neutral for that arm, and omits exchange donor cost. A supplementary check
sums even the entire extra recorded acquisition for those diagnostics, the
loader, the first fit if needed and the branch. All cases pass under 30 CPU
seconds with each peak under 4 GiB, maximum sum 2.015 seconds rounded up.
This does not reduce observation usage. CPU and memory refer to recorded
values. Grade compute is separate.

## Finite bound, after measurement

For a shared deterministic policy on these indistinguishable prefixes, the
frozen executable must emit the same integer in 0..8 on any given goal in
both worlds. This also holds conditional on shared policy randomness. Relax
the problem by permitting an omniscient code per goal and two unrelated
real affine heads, even after revealing all targets. For a code c and target
count t, a normalized affine head h+s c hits if its distance to t is within
the normalized tolerance. The reader bounds the radius outward in millionths
using exact fractions of the actual binary64 scale and goal construction
errors. The radius stays strictly below half a unit.

Each possible hit imposes a closed strip in the (h,s) plane. A feasible
collection with two distinct codes has bounded intersection and a vertex
at two nonparallel strip boundaries. A collection using just one code can
be extended to such a vertex using a second code and any target. Thus
enumerating pairs of codes, target counts and signs contains a superset
of every attainable hit set. Per head, discard duplicate and dominated
sets after restricting to actual target counts. For each observed target
pair, let A and B be the masks of hitting codes for its two heads. The best
joint reward is one point for a nonempty union plus one for a nonempty
intersection. Sum by pair frequency and maximize over surviving heads.

In group order the resulting maxima of the relaxation are **187, 204, 190,
189, 196, 186, 188 and 195** out of 256. A second enumeration at strictly
smaller tolerance gives matching witnesses. Each witness [h,s,d] means
(h+s c)/d in count units. Direct rational checks against both actual target
lists attain the outer bound. No pair can reach 104 on both sides with
the same frozen code and separate affine heads. This is a conditional
finite obstruction. It leaves open other buyers that separate earlier,
other goals, and any strategy permitting a structural rebuild.

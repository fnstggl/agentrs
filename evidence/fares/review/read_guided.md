# Independent readback of guided proposals

On 400 paid prefixes I reconstructed 2,400 forward evaluations from the saved local parameters. I grouped route pairs by elapsed time and multiplicity, reconstructed the timing context, and checked input, quantized edge and clock digests against each release. I used PyTorch operations in the original precision and order. I checked parameter fingerprints and stage identities against the training traces. Separate practice evidence covers the origin of these parameters.

The exchange reader maintains four membership bit sets and computes the change in within-group score directly from those sets. It reuses the independent window pricing and synthetic projection reader in this directory. The nine distinct searches per prefix matched at 3,600 calls including early exits. This covers 372,670,464 trial slots including initializations and equal-group draws. It also matched the 4,400 projected rankings, raw choices for Peak Guide, and exact equality of Identity with Guide except for costs. Identity is checked against the independently obtained result without a second identical simulation.

Guide and Disabled differ in how the learned edges enter the draw. Disabled still computes them. The primary projection uses paid errors and synthetic fares. The clock preference enters raw selection and additional ranked projections. Alone still uses answers in its features, early stop and final projection. Only its dynamic search omits the paid error term. Guide changed all 223 non-stopped banks relative to Disabled and changed 117 deployments, 116 in grouping and one in clock only.

## Deployment and retained support

All 5,200 artifacts and 7,800 grades matched the byte, transition, displayed-sign, feature and cost checks described in read.md. No misses, ties or frozen sign changes occurred. The peak reported CPU including sign fit was 2.612 seconds rounded up and peak residence was 330,864 KiB. Historical time, memory and execution isolation remain outside the arithmetic checks.

The retained reader regenerated all 5,200 reach records on 417,376 entries plus the 5,200 released choices. It fits each sign on paid answers before evaluating the fresh journeys. It verifies assignment and rule coverage, bank hashes, paid residuals, exact prices, selected grades and conditional maxima. Fifteen releases beat the best unedited entry. Examiner maxima bound selection from those entries alone. They allow hindsight after evaluation and cannot serve as deployed scores.

Mean Guide minus Disabled over the five schedules and eight groups is shown below. The 32 rows use fresh programs. Schedules and laws share installations and noise.

| Law | Orders | Deployed Q difference | Hindsight maximum difference |
|---|---:|---:|---:|
| Issue | 16 | .00450 | .00536 |
| Extend | 16 | .00527 | −.00852 |
| Issue | 32 | .00974 | .00673 |
| Extend | 32 | .02654 | .01188 |

Accounting for Identity as an actual call and shared draws once, the implied work is 4,000 solves and 4,800 projections. This gives 405,553,152 trial slots, 55,821,704,064 generation ticks and 4,542,147,456 projection ticks. Each linked arm logs generation and its own projection, while its solve CPU also covers the paired projection where present. Summing those arms as independent jobs would double count common generation. The separate retrospective reach calculation used 3,109,907,456 ticks. These counts describe logical simulations.

## Intervention

The intervention reader recalculated the 216 legal swap utilities on all 80 grouped Guide cases, checked the 120 unaffected controls, then reconstructed all 600 releases and 1,200 grades. The target maximizes predicted drop. The sham minimizes absolute predicted change after excluding that target, breaking ties by route order. Both changed observed behavior on every grouped case. Only 30 shams had exactly zero predicted change, with 26 positive and 24 negative. A sham is a real perturbation. The receipt's near count means an absolute Q difference at most .01 versus intact. Restoration recovered the original bytes. At 16, mean intact minus cut was .01017 Issue and .01974 Extend. Intact minus sham was .00071 and .00800. These are descriptive effects on this panel.

## Reproduction

Run from the evidence root with the recorded numerical stack. Exact trajectory and utility digests can depend on the library versions. No producer solver library is loaded.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d=fares/review
td=$(mktemp -d)
export FARES_READ_LIB="$td/check.so"
c++ -O3 -std=c++17 -fPIC -shared "$d/read_guided.cpp" -o "$FARES_READ_LIB"
buyers=(plain pairs star active rival)
python -B -m unittest fares.review.test_read_guided
python -B -m fares.review.read guided "${buyers[@]}" | cmp - "$d/read_guided_grade.json"
python -B -m fares.review.read_intervention "${buyers[@]}" | cmp - "$d/read_intervention.json"
python -B -m fares.review.read_retained "${buyers[@]}" | cmp - "$d/read_retained.json"
python -B -m fares.review.read_guided "${buyers[@]}" | cmp - "$d/read_guided.json"
```

Only the last command requires local snapshots in `work/.cache/fares/prior` or an explicit `--prior DIRECTORY`. It loads them on CPU with `weights_only=True` and fails on missing snapshots. To regenerate, run `python -B -m fares.train 0 1 2 3 4 5 6 7` on a scratch copy with the training traces and prior cache initially absent. Existing traces skip training. Pass the regenerated prior directory to the reader using the original evidence tree. It uses archived storage counts, as regenerated checkpoint metadata can differ. The check reproduces data dependencies from paid prefixes, without independent attestation of historical timing or a full optimizer replay.

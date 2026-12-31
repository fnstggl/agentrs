# Independent Rival replay

For Rival on its own 40 tapes all 448 post-probe adaptive choices matched. The other 832 orders follow from calibration, law identification or the common-order branch. The new checker reconstructs admissible whole rankings and their signatures, then enumerates six-seat covers by recursive intersections of arbitrary-width integer sets on demanded bins. It uses the published pivot order and symmetry rule so that deterministic sampling can match. A small library provides C++ standard shuffle and MT19937 variates, with the same standard library version required to reproduce that ordering. All 12,891 leaves on 177,658 nodes matched. Each adaptive search was exhaustive. The checker regenerates the sampled predictions, shortlisted offers, entropy, reduction and selected index. It obtains expected pair distances via sums of sorted tally differences instead of packed comparisons. Coverage is conditional on the shared policy specification. The traversal work estimate in 64-bit mask operations is aggregated from logs.

For all 400 decisions across the five schedules the reader checks mode, display code, shortcuts and paid predictions. It re-enumerates the supports and mass of all 210 complete nonliteral searches, including 818 leaves on Rival. Thirty other searches hit a cap, 29 on Pairs and one on Breadth. For them the reader checks the reported stopping criterion, initial filtering, pair intersection accounting and the emitted assignment against the observations. It does not replay their repair chains, estimate mixing, or treat partial mass as a posterior. The other 160 decisions use the exact literal control. Every emitted medoid matches its paid data. In 17 decisions off the Rival schedule, the forecast projection has nonzero paid error. Projection is free to leave the compatible set.

On Rival itself, the checker replays the two synthetic selection scores and graph choices on all 48 searches, including the single compatible ranking shortcut. It regenerates the 1,024 draws and their empirical count probabilities. It evaluates utility as a sum of survival functions, directly sums over allowed subsets in the Static recurrence and uses a separate scan for Sticky. It verifies accepted move counts and score differences within 1e−11. All other schedules take the recorded objective nominations as given. Standalone grade checks on all schedules cover every nominated program with the scalar and vector cross-checks in read.md, including the identity release on Rival. They also include a complete base search replay on the fifth schedule.

## What became known?

In read_project.json, ordered counts include all 720 possible seat labels when the rankings are distinct. Unordered counts allow repeated rankings within a signature class and multiply combinations with repetition across classes before summing over covers. The reported prior mass equals the ordered count divided by 720. For at most 2,000 unordered profiles the checker also counts distinct response functions under Static across all 255 menus, including the Static counterfactual for Sticky profiles. Larger entries are left null.

At 16 every Sticky case retains 1,320 to 23,040 unordered possibilities. At 32 each has a single unordered ranking profile, so for these measured histories the exact Sticky scores follow from identification. Static retains 8, 4, 1, 1, 1, 1, 2 and 2 distinct response functions at 32. The medoid and projection each hit the true Static function in six cases. These counts cover the acquired evidence on this development panel. They are not a theorem of universal recovery at 32.

## Reproduction

Use the setup and mask helper in read.md, then run the following from the evidence directory.

```sh
for name in random scan
do
  c++ -std=c++17 -O3 -shared -fPIC "$r/read_$name.cpp" -o "$scratch/read_$name.so"
done
export ASSORTMENT_READ_RANDOM="$scratch/read_random.so" ASSORTMENT_READ_SCAN="$scratch/read_scan.so"
python -B -m assortment.review.read_tapes rival | cmp - "$r/read_rival_tapes.json"
python -B -m assortment.review.read_search rival | cmp - "$r/read_rival_base.json"
python -B -m assortment.review.read_rival | cmp - "$r/read_rival.json"
python -B -m assortment.review.read_project rival | cmp - "$r/read_project.json"
python -B -m assortment.review.read_project plain pairs wide breadth | cmp - "$r/read_cross.json"
python -B -m assortment.review.read_grade base-rival challenge-rival | cmp - "$r/read_rival_grade.json"
python -B -m assortment.review.read_grade challenge-plain challenge-pairs challenge-wide challenge-breadth | cmp - "$r/read_cross_grade.json"
```

# Readback of the joint banks and released programs

All 160 nontrivial banks of 1,024 draws reproduced byte for byte. The temporary exchange file is a gzip-compressed JSON list in buyer, group, law and deadline order. Each record contains b, g, k, n, bank (hex of row-major little-endian uint16 indices), and sha (digest of those bytes). The reader checks each one against the corresponding archived bank digest. The printed seal covers the canonical list independently of compression metadata. The 240 common-order bypasses have no bank.

For 130 banks, read_samples uses the independent integer-set enumerator and weighted sampler from read_rival. For the other 30, read_chain generates a first witness on 28 prefixes. On two Pairs prefixes with zero recorded leaves it instead runs the fixed-start repairs from the registered state. This conditions on the observed failure to find a leaf before the recorded work cap. No wall-clock stop is used in reconstruction. At every pair update it intersects the sets of signatures allowed by the two current votes. A digit sum identifies the complementary signature without carries. Candidate probabilities are proportional to the product of class sizes. The replay checks repair work, pair updates, examined pairs, changes and emitted ranks. It does not repeat the discarded search up to the cap. Matching the samples says nothing about chain mixing, reachability of every compatible profile, or the error of estimates obtained from those samples.

All 163,840 retained draws fit every corresponding paid observation exactly, which fixes their rotation uniquely via the first singleton. Summing distinct counts separately by bank yields 136,000 profiles. The reader reconstructs predictions on all 96 hypothetical orders and computes the first, mean and medoid decisions. For the medoid, it uses the count frequency table on each item and order to sum absolute distances. For model-based decisions it checks links to the earlier stored forecasts, the emitted index and program, and identity replay. Independent regeneration of neural parameters and forecasts is outside this reader. The separate grade checker reassembles and exercises all 3,200 released artifacts, including bypasses. It checks all 4,800 grade entries with both rotation fits on the frozen builds. None of the rotations changed. Combining the earlier cold-start sensitivity with read_joint_cold.json exactly reproduces sensitivity.json. Every reported deployment remains eligible. The largest adjusted Joint CPU time is below 2.773 seconds. These are checks of stored timings.

For each of the 160 banks read_nominees also measures all draws on the future evaluation set. Its output reports vote totals by schedule, law and fresh deadline, including hindsight extrema. These use evaluation answers only after the programs are determined. Across schedules, the learned decision trails prediction by the mean histogram in all four law-by-deadline totals. On Rival Sticky at 32 the lowest and highest scores across all draws are both perfect for every group. With one compatible ranking multiset in each of these histories, varying the selector cannot change those predictions. Repeated results on the same eight development groups are dependent.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
r=assortment/review
scratch=$(mktemp -d)
c++ -std=c++17 -O3 -shared -fPIC "$r/read_random.cpp" -o "$scratch/read_random.so"
export ASSORTMENT_READ_RANDOM="$scratch/read_random.so"
python -B -m unittest assortment.review.test_read_nominees
python -B -m assortment.review.read_samples "$scratch/joint_banks.json.gz" | cmp - "$r/read_samples.json"
python -B -m assortment.review.read_nominees "$scratch/joint_banks.json.gz" | cmp - "$r/read_nominees.json"
python -B -m assortment.review.read_grade joint-rival joint-wide joint-pairs | cmp - "$r/read_joint_grade.json"
python -B -m assortment.review.read_grade joint-plain joint-breadth | cmp - "$r/read_joint_remaining.json"
python -B -m assortment.review.read_cold joint | cmp - "$r/read_joint_cold.json"
```

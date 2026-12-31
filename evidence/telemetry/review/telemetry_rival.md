# Independent readback of the telemetry competition

## Results

The [fixed readers](telemetry_fixed.md) also replayed all 40 feedback tapes. The 1,200 discretionary words contained 9,600 forecasts. Their maximum absolute discrepancy was 1.16e-14. The eight intermediate joint entropies per word agreed to 3.29e-14. All 844 quotas attained the minimum of the independently computed expected posterior variance and exactly the requested number of positive frames under the nominated graph. The remaining 356 words had no quota.

The same inclusion–exclusion reader recovered all 64 clean counts for feedback. Of 16 changed loggers, 13 had unique support at 16 and all 16 at 32. Neither deadline admitted an alternative update policy on those inputs. This diagnostic grants noise-free events on fixed orders.

The additional D01 audit covered 160 base artifacts for feedback, 640 ordinary and 640 refined artifacts across the four buyers. That is 2,200 deadline records beyond the initial three designs, or 6,758,400 held predictions. All passed the recorded resource cutoffs. The largest program used 191 nodes, 17 cells and 6,876 charged units. The largest per-method fit charge was 3.606 CPU seconds rounded up. Independent head and score discrepancies were below 4.56e-14 and 1.63e-14 respectively.

| Buyer | Ordinary projection, true graph at 16 | Ordinary cold, true graph at 32 | Stable cold, true graph at 32 | Stable cold, Q ≥ .97 at 32 |
|---|---:|---:|---:|---:|
| Blind | 19 | 31 | 31 | 38 |
| Cover | 16 | 22 | 22 | 26 |
| Mixed | 23 | 27 | 27 | 31 |
| Rival | 34 | 37 | 40 | 40 |

Each column counts devices out of 40. The stable cold graph on adaptive orders recovered both the exact pair set and reference policy on all 40 devices, reproducing all 122,880 held clean bits. This success applies to the 32-word rebuild. A program frozen at 16 keeps its original structure when its sensor probabilities are recalibrated.

The three additional recoveries were Adjacent devices 360500, 360506 and 360507. Each final graph was already the adaptive search's reported point and most frequent graph after 16 words. Repricing just the distinct public prefix leaders on the 32-word history gives log evidence at least 85.30, 103.75 and 91.11 above the corresponding earlier class estimate. This suffices to trigger replacement even without the additional neighbors. The point log joints improved by 49.49, 70.79 and 70.67. This check explains these recoveries without appealing to held grades.

## Independence and limits

* `telemetry_bank` calls the submitted C++ `Belief` generator solely to recover structural particle multiplicities from the 1,162 distinct paid prefixes. Each call uses that prefix only. The reader obtains no fitted head, candidate scores or future replies from this bridge. It has the same sampler dependency and numerical sensitivity as the search.
* `telemetry_feedback` recomputes conditional events with two incidence bitsets, exact integer nuisance likelihoods, posterior means and the eight probabilities on the committed word. It derives entropy by matrix convolution with the 6% symmetric bit-flip channel. Quotas use an independent MT19937-64 stream for the 256 synthetic integration words and sum future posterior variance over all count pairs. Pre-answer commitments link each decision to its actual prefix. These checks cannot date an archive or certify the original process boundary.
* `telemetry_weights` and `telemetry_search` check selected log joints, every exact single-edge competitor, estimated family masses given the reported large-family normalizers, meter identities, proposal counts, admissions, exclusions, annealing, replacement rules and projection work. The maximum mode-mass discrepancy was 8.77e-11. The largest log joint discrepancy was below 4.70e-13. The shared charge for each refined search is counted once in physical totals and fully against each method in separate totals. Timings and memory are taken from the recorded meters. The short histories have 8, 12 and 15 words for 16, and 16, 24 and 31 for 32. The short-prefix ledger includes 448 initial particles per policy and another 448 joint representatives per prefix.
* `telemetry_seeds` independently computes a lower bound from the two public leader types on all 240 adaptive short prefixes. The audit does not re-optimize each rejected offer, enumerate the unrecorded cloud of all visited graphs, prove global MAP optimality, or independently reconstruct the projection quadrature. The search's large-family estimates are approximate. Eight paired development groups do not establish reliability on other groups.

## Reproduction

Use the evidence root, a temporary directory and a single CPU thread. The recorded host had Python 3.12.14, NumPy 2.5.4, GCC 14.2.0 (Debian 14.2.0-19), glibc 2.41 and x86-64 AMD EPYC 9V74, with `-march=native` resolving to `znver4` and FMA enabled. Original shared libraries were built with `g++ -std=c++17 -O3 -march=native -fPIC -shared telemetry/rival.cpp -o work/.cache/telem_rival.so` and the corresponding `telemetry/stable.cpp` to `work/.cache/telem_stable.so`. Only the sampler bridge needs compilation for the following replay.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
tmp=$(mktemp -d)
python -B -m unittest telemetry.review.test_telemetry_rival
python -B -m telemetry.review.telemetry_check --fit base --grade checks rival
python -B -m telemetry.review.telemetry_ident rival
python -B -m telemetry.review.telemetry_check --fit fit --grade grade blind cover mixed rival
python -B -m telemetry.review.telemetry_check --fit refine --grade checked blind cover mixed rival
python -B -m telemetry.review.telemetry_search
python -B -m telemetry.review.telemetry_seeds
g++ -std=c++17 -O3 -march=native -fPIC -shared -Itelemetry telemetry/review/telemetry_bank.cpp -o "$tmp/native.so"
g++ -std=c++17 -O3 -fPIC -shared -Itelemetry telemetry/review/telemetry_bank.cpp -o "$tmp/generic.so"
python -B -m telemetry.review.telemetry_compiler "$tmp/generic.so" "$tmp/native.so"
python -B -m telemetry.review.telemetry_bank "$tmp/native.so" "$tmp/banks.gz"
python -B -m telemetry.review.telemetry_feedback "$tmp/banks.gz"
```

The corresponding JSON receipts, in order, have suffixes `base_rival`, `ident_rival`, `fit`, `refine`, `search`, `seeds`, `compiler` and `feedback`. The bank command emits a count and intermediate digest. Local regeneration of the native banks took about 81 CPU seconds and independent forecast arithmetic about 10.5 CPU seconds.

**Portability warning.** An initial generic-target regeneration took about 126 CPU seconds and failed the forecast check. At Adjacent 360500 after six words the same source compiled without `-march=native` produced a different bank and maximum forecast change 0.02332. The original target brought the maximum error on that prefix below 5e-16. `telemetry_compiler` preserves both measurements. Floating-point sensitivity can change sampled decisions, so exact sampler replay depends on the toolchain and CPU. The serialized D01, integer likelihood, price and grade checks can run without that replay.

# Repeated service readback

All 2,400 deliveries reproduced the decision, fitted sign, artifact, wire
digest, error counts, cumulative charges and stored byte count. No event
missed the resource limits. The .95 quality test passed on 1,758 deliveries,
including repeated observations of the same program. At the shared
eight-order prefix, Sequence scored 19,993 and Concurrent 20,328 out of
24,576 bits on either schedule. Early quality alone fails the requirement.

The table gives percent CPU savings of Retained against each alternative
over the complete four-request stream. Each figure compares sums over the
same eight groups. Negative values mean Retained cost more.

| Schedule and law | Cold | Sums | Erased | Memo | Whole |
|---|---:|---:|---:|---:|---:|
| Uniform Sequence | 4.1 | 0.7 | 13.0 | −2.9 | 10.1 |
| Uniform Concurrent | 10.4 | 5.3 | −0.4 | 6.1 | 15.0 |
| Entropy Sequence | 12.7 | 0.3 | −2.2 | 5.5 | 4.7 |
| Entropy Concurrent | 3.1 | 9.1 | −7.3 | −7.6 | 1.9 |

None reached 20%. Generic Memo also reused more history. Over Uniform,
Retained reused 169 site vectors covering 1,960 prior orders, and Memo
180 covering 2,068. Over Entropy the corresponding numbers are 254 and
3,112 versus 256 and 3,128. The effects archive calls the sum of prior
orders “hits”. The readback reports that sum as prior_orders and counts
distinct reuse events as hits. A repeated order in two vectors contributes
twice to prior_orders. No extra orders were purchased. The field
fragments_times_orders counts the remaining logical factor and order
combinations. Packed instructions may still traverse a partially used
eight-order block. Retained peaked at 406,255 bytes and Memo at 866,538,
both below 1 MiB. The largest delivered envelope was 74,623 bytes.

## Method and limits

The reader uses the separate mark_math, search_sites, search_machine and
whole_read checks. It verifies the response and order price for each
tape, accepting the recorded acquisition decisions. It reconstructs the
live ranking at all 320 schedule, installation and deadline combinations
from paid prefixes and the saved 1,000-installation prior. It checks the
ordering of all six methods and both request patterns. Every delivered
code and mark is compared to a separately evaluated D01 state machine,
including identity against the original 16 and fresh 32 releases.

An independent recurrence tabulates every pair of eight-step start and
cancel masks. It computes individual losses per order for all 12,168
fragments, checks each retained prefix and adds only new losses, then
checks all 21,132 vector seals across methods. As a differential test
the compiled loss routine under review was run on 3,349 distinct
prefix, nomination and reuse-length combinations. The tests include
partial eight-order blocks at order 12, changed prefix bytes and aliasing
of the selected proposal. All four passed.

The state replay reproduces eligible parent filtering, loss-table keys,
eviction, erasure and generic reuse. It serializes the independently
reconstructed state using Python marshal, including object sharing in
whole-history records. Only bytes created locally are unmarshalled. Size
equality is conditional on that serializer and Python runtime. Raw service
blobs were not archived. The replay also checks 120 stream summaries,
300 quality cells and 350 paired effects from the work section of
effects.json.gz. It recomputes the registered bounded CPU contrast as
0.8 times challenger seconds divided by five minus retained seconds
divided by five. That contrast is separate from the descriptive ratio
above.

This review checks arithmetic on recorded clocks and high-water marks.
It cannot authenticate them, certify process isolation or prove that the
chosen implementation was the fastest available. The replay took roughly
24 CPU seconds on one thread, separate from the measured service.

## Reproduction

From the evidence directory with the original CPU Python environment
and the eight live checkpoints from marking.learn, run

    mkdir -p work/.cache/marking
    g++ -std=c++17 -O3 -fPIC -shared marking/loss.cpp -o work/.cache/marking/loss.so
    python -B -m unittest marking.review.test_service_read
    python -B -m marking.review.service_read

The --python-only option skips only the extra compiled comparison and
sets native_calls to zero. The fixture tests still use the native library.

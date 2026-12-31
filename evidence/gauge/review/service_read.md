# Independent service readback

Run from the evidence directory with one numerical thread.

```sh
python -B -m unittest gauge.review.test_service_read
python -B -m gauge.review.service_read | cmp - gauge/review/service_read.json
python -B -m gauge.review.service_read archive | cmp - gauge/review/service_read.json
```

The full route reads the frozen local proposer and ranking snapshots. It reconstructs integer statistics on newly appended orders, local cache keys and misses, learned projections, both exchanges, candidate ranks and the delivered program. The archive route takes continuous outputs and edit choices as supplied, with structural checks on their binding. It cannot verify latent score digests beyond comparing them across methods. Both routes reproduced the receipt.

Both check recorded orders against independent simulated replies, regenerate the goals, verify prefixes, reconstruct the 72 edits and selected graph, and check D01 transitions, display fitting, exact delivery bytes and grades. They share the prior independent gauge readers and import no producer modules. The reader derives retained lengths using CPython marshal field sizes, including repeated field-name references in the whole-history cache. Stored bytes were measured in the study but their contents were not archived. Tests exercise synthetic storage shapes and counterexamples. Verification covers eligibility and summed fees, without clock authentication, training replay, buyer choice replay or an external assessment.

## Costs and outcomes

Across two buyers, 960 streams and 2,400 deadlines, every request was within the recorded caps. Maximum cumulative fit CPU was 3.671 seconds or less. The maximum process high water was 340,756 KiB and maximum variable storage 40,826 bytes. The isolated 3.588-second first load on Horizon Keep with fresh inference is included. Setup can dominate a pooled timing. The receipt separates load, request-only and cumulative fit CPU and lists paid buyer CPU separately. The prior training history is fixed and shared across methods. Program and head serializations totaled 141,487,062 bytes across deliveries. All 1,440 decisions at 16 and 32 matched the original commits.

Every method delivered the same bytes on matching prefixes. Relative to fresh, 3,399 continuous coefficients differed across 205 responses by at most 0.000003815. All score digests and chosen edits agreed. Across methods 1,854 requests missed the .95 quality target, including every Rewire, Filter and Flux response. The final-only requests had the same quality as the final responses in the repeated streams.

For repeated requests, each buyer had 2,880 potential local projections. Reuse by the retained method occurred at all 120 follow-up deadlines per buyer. On Horizon it saved 973 projections. Of these, 473 involved slots with previous reports. On Info the counts were 1,388 and 541. More than half of the reuse on each buyer involved slots that still had no reports. Generic feature memoization saved 1,397 and 1,934 projections, including 409 and 507 from same-request duplicate slots. Whole-prefix caching never hit on these growing histories. Neither retention nor full-prefix storage can benefit a fresh final-only stream. Generic feature memoization can still exploit within-request duplication.

| Buyer | Rule | Mean quality at 32 | Retained CPU / erased CPU | Pairs saving at least 20% |
| --- | --- | ---: | ---: | ---: |
| Horizon | Filter | .91340 | 1.016 | 0/8 |
| Horizon | Flux | .87626 | 1.008 | 0/8 |
| Info | Filter | .91904 | .998 | 0/8 |
| Info | Flux | .87834 | 1.113 | 0/8 |

The ratios compare summed cumulative CPU across the eight matched groups on repeated streams. The receipt also includes individual ratios against erasure, median paired ratios and comparisons with the remaining alternatives. Lower is better, with .80 required. Even the single required comparison against erasure fails for both dynamic rules on both schedules. Projection reuse alone did not establish the required service advantage. The reader reports descriptive contrasts, with no new inferential family or timing extrapolation.

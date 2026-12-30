# D09 • keeping alternatives reduced transfer harm

**Retire this source. The new procedure did not establish useful
learned transfer.** The recipient benefited from being allowed to
use its own evidence outside a proposed structure. Even with the
donor deleted, the posterior method improved all four sample means
over hard fitting. The learned payload did not reliably improve
over that stronger deletion baseline. This is the second and final
revision of the ordinal design. The [conditional information
result](decision.md) and original losses still hold.

[Plan](uncertain.md) · [All 100 contrasts](uncertainty.json)
· [Practice replay](review/prior_review.md) · [Evaluation replay](review/review_uncertain.md)

## Separate the content of the message from the recipient algorithm

Training used 80,000 new paired practice sessions, each with 16
measurements of the first law and 8 measurements plus 96 later
decisions for the second. An earlier recurrent estimator supplied
unsigned features. Gradients from the second instance's decisions
passed through a differentiable ridge fit to teach a new network
which terms to propose. Only six unsigned dependencies were sent.
No numerical confidence, example, sign or weight survived.

Under hard transfer the recipient fitted just those terms. With
the message deleted it selected its own six. Under soft transfer
the recipient retained 8,192 consistent posterior draws, doubling
the weight of a draw once per match to a proposed term. Without the
message all draws kept equal weight. Every arm used the same old
safeguard on compatible observations. Deployment used a single
integer program. Neither test used the true six slots.

Each cell is percent correct on 16,384 fresh decisions from the
original 32 paired recipients per condition, using eight purchases.
These are the same goals as the initial diagnostic. No extension
of the development sample.

| Recipient | Class | Type | Deleted | Old payload | New payload | Rotated | Wrong roles | Conventional inclusion |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Hard | Same | Aligned |81.51|81.30|81.08|81.09|80.38|81.30|
| Hard | Handoff | Aligned |81.98|80.63|81.28|80.34|79.84|82.09|
| Soft | Same | Aligned |82.33|82.68|82.55|82.56|82.36|82.46|
| Soft | Handoff | Aligned |82.19|82.08|82.15|81.99|82.08|82.31|
| Hard | Same | Misleading |82.59|80.77|80.91|80.57|80.21|81.29|
| Hard | Handoff | Misleading |81.21|79.55|79.65|79.64|80.31|80.12|
| Soft | Same | Misleading |83.42|83.42|83.52|83.42|83.37|83.48|
| Soft | Handoff | Misleading |82.42|82.17|82.27|82.35|82.22|82.32|

Aligned gains over deletion were −70 and −114 decisions under hard
transfer, +36 and −6 under soft transfer. Soft same-shift gained
0.22 points (descriptive pointwise bootstrap range 0.07 to 0.36),
but lost 0.01 versus rotated and 0.13 versus the old payload.
The corresponding soft handoff change was −0.04 points (−0.40 to
+0.29). On misleading cases, the two hard losses of 274 and 256
decisions became a gain of 17 and a loss of 25. All 126 unprotected
records had different outputs after applying the soft message.
Both soft fits used 83–84 nonzero coefficients, so this is weighting
an existing space of possible actions. The eight independent
histories leave simultaneous intervals too wide to verify positive
effects or the two-point damage limit.

Independent training replay reproduced 8,000 updates, 48 saved
model and optimizer states and 57,376 gradient entries checked via
a separate primal calculation. The deployment reviewer reconstructed
all 128 polarity normalizations, 1,572,864 draws, 3,328 grade
records and 100 contrasts with the shared native sampler and
independent downstream calculations. It also checked 156 typed
programs directly. These are internal checks. No sign-off or
promotion. Training took 189.06 CPU seconds for 9,600,000 fresh
choices. The 64 sender and 128 recipient computations used 61.58
and 402.95 CPU seconds, including controls and 155.93 for grades.
Each sender and recipient used exactly the earlier purchases.
The six-slot payloads cost 6,272 bytes across all recipients.

## Service result

**RETENTION_UNSUPPORTED.** The [separate test](service.md)
used all 128 streams and fresh requests for 16 decisions at each
deadline. Program identity, grades and timing are in
[the service record](service.json). Reusing a learned subexpression
and memoizing that same function generate identical work by
construction. The actual outputs also matched erasure and the
original fresh network at every deadline.

| Procedure | CPU s, four requests | CPU s, final only | Correct of 2,048 at 4 / 8 / 16 / 32 |
|---|---:|---:|---|
| Retain |4.34|1.22|1849 / 1861 / 1918 / 1912|
| Memo |4.46|1.27|1849 / 1861 / 1918 / 1912|
| Erase neural cache |4.33|1.29|1849 / 1861 / 1918 / 1912|
| Fresh |4.64|1.24|1849 / 1861 / 1918 / 1912|
| Incremental ridge |5.72|1.28|1840 / 1862 / 1880 / 1740|
| Fresh ridge |5.58|1.28|1840 / 1862 / 1880 / 1740|
| Old counter |1.06|0.33|1836 / 1858 / 1867 / 1849|

No misses. The retained arm used up to 57,156 payload bytes plus
20,664 model bytes. Common covariance preparation used 0.10 CPU
seconds. The reported memory covers retained payloads. The process
peak was 322,264 KiB. Initial off-panel testing caught a byte counter
incorrectly treating an exported string as a tensor. The corrected
implementation was committed before service. A separate internal
arithmetic check matched 4,480 deadline grades and earlier graph
hashes. There is no independent timing measurement. Training, common
acquisition, question preparation and evaluation are separate.
The required ten percent CPU saving fails even at the point estimate.

```sh
python -m matchup.teach 0 1 2 3 4 5 6 7
python -m matchup.settle 0 1 2 3 4 5 6 7
sha256sum -c matchup/portable.sha256 matchup/uncertain.sha256 matchup/service.sha256
python -m matchup.uncertainty | cmp - matchup/uncertainty.json
python -m matchup.service_report | cmp - matchup/service.json
python -m matchup.check_service
```

Run in the preparation environment from [the first decision](decision.md).
The archives include timing. Use the published summaries for integrity
checks and a separate scratch copy without the generated archives
for a new timed run. The next [routing study](../lanes/plan.md) tests
whether a richer output can expose a hidden computation directly.

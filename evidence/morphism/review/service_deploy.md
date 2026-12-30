# Independent service receipt check

Run from the evidence directory with one BLAS thread.

```
python -m morphism.review.test_service_deploy
python -m morphism.review.service_deploy | cmp - morphism/review/service_deploy.json
```

This internal audit paired all 512 active transcripts with the panel and
service archives. It regenerated the paid prefix, 64 service questions,
method orders and host outputs. It checked all 17,920 requests, including
the 32-row request served alone. Of 286,720 recorded answers, 278,762
were correct. No recorded request crossed any limit. The maximum recorded
cumulative work was 5,755,356 advances. The maximum retained bytes were
59,499 under the specified accounting, plus model parameters when used.

| Method | Multi correct / 32,768 | Multi advances | Final alone correct / 8,192 |
|---|---:|---:|---:|
| Carry | 31,683 | 324,020,472 | 8,119 |
| Memo | 31,683 | 324,020,472 | 8,119 |
| Erase | 31,631 | 325,232,484 | 8,119 |
| Cold | 31,631 | 314,161,132 | 8,119 |
| Greedy | 31,658 | 18,500,928 | 8,144 |
| Witness | 31,763 | 27,079,901 | 8,159 |
| Public | 31,759 | 286,214,197 | 8,175 |

Carry and prefix memo match in program digest, answers, work records and
counted advances for every request. Erase and cold match in predictions
and programs. These observations preclude attribution of the carry result
to a specialized memory system under the stated criterion.

The JSON reports correct counts per group and summaries by stream,
method and request. Advances are increments, retained bytes are summed
snapshots. For 16,606 requests, the reader matched the transmitted
program digest to a freshly refitted archived graph and independently ran
all 16 queries (attested). Of these, 12,052 also had a specific expected
program (bound). All 16- and 32-row multi carry and memo requests match
the corresponding active live and reopened graphs. For the other 1,314
requests the program itself could not be recovered from these graph
archives. The reader still checked their answer scores and request
binding, and checked for inconsistent responses to repeated program
digests on identical requests.

The audit checked work and storage arithmetic from the archived counters
and the editor update schedule. It bounded incremental or early public
screening work on 980 requests lacking exact independent screen counts.
Witness prior lengths were checked against possible encodings with the
reported solution count. The reader did not rerun searches, reconstruct
every cache entry, or measure CPU time, process memory or wall time.
Reported CPU values enter the limit check. Tests perturb work, order of
updates, queries by digest, answers, program identity and storage and
exercise each strict limit at the boundary and one unit over it. These
observations concern exposed cases and do not establish a gate result.

# Repeated decisions, learning curves and cost

**RETENTION_UNSUPPORTED.** No missed deadlines. CPU numbers are
observed on one thread and vary with setup and system load.
The [service comparison](requests.md) includes handling the
incoming evidence, consistency checks, selection, refitting,
serialization and inference within each timed request. The
[reader](review/service_check.md) checks arithmetic and
reconstructs outputs. It cannot authenticate physical timing.

| Policy | Hits at 4 | 8 | 16 | 32 | CPU s through 32 | Final alone CPU s |
|---|---:|---:|---:|---:|---:|---:|
| Fresh | 2,320 | 2,371 | 2,365 | 2,556 | 10.304 | 2.843 |
| One program cache | 2,320 | 2,371 | 2,365 | 2,556 | 9.566 | 2.706 |
| Learned, diverse | 2,320 | 2,369 | 2,365 | 2,556 | 10.813 | 2.651 |
| Learned, ordinary list | 2,320 | 2,369 | 2,365 | 2,556 | 10.845 | 2.759 |
| Equal costs | 2,324 | 2,331 | 2,354 | 2,556 | 10.084 | 2.682 |
| Reservoir | 2,303 | 2,345 | 2,317 | 2,557 | 9.522 | 2.695 |
| Single sample | 2,303 | 2,337 | 2,319 | 2,557 | 7.486 | 2.175 |
| Installed plus routing | 2,190 | 2,146 | 2,151 | 2,184 | 5.093 | 1.614 |

Each column has 2,560 answers in 80 service
streams over 16 paired generator groups. Final alone uses the
same 32nd requests with a fresh start. Keeping eight alternatives
cost 13.03% more than the one-program cache, with two fewer
hits at 8. Among 147 list reuses, 144 were unchanged or simple
cases. Only three advanced a different program, all at 8.
Despite 57 different stored lists, enforcing diversity did not
change the executed programs or their predictions at any
deadline. A 10% saving was required. The point contrast alone
fails, before uncertainty testing. Library and grammar setup
took 0.12 CPU s, fixtures 1.05. These are shared outside the
timed requests. Maximum reported state in the learned diverse
stream at 32 was 46,990 bytes. Individual requests received
identical prefix and goal allowances.

## Learning trajectories

[Seek replay](review/curve_check.md) uses previously paid
measurements. For each row the measured cost learner saw the
stated prior practice. The original buyer had already practiced
on 10,000 paired tasks, including on the Flat row. Targets are
fixed across all caps. The final column applies the 16 selection
with a cleanly fitted reversal at 32.

| Practice and law | 0 | 1 | 2 | 4 | 8 | 16 | 32 frozen |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 Latch | 2,175 | 3,129 | 3,129 | 3,126 | 3,241 | 3,253 | 3,253 |
| 100 Latch | 2,175 | 3,129 | 3,129 | 3,126 | 3,254 | 3,250 | 3,250 |
| 1,000 Latch | 2,175 | 3,129 | 3,129 | 3,119 | 3,241 | 3,304 | 3,304 |
| 10,000 Latch | 2,175 | 3,129 | 3,129 | 3,126 | 3,244 | 3,334 | 3,334 |
| 0 Recheck | 2,202 | 3,216 | 3,216 | 3,165 | 3,297 | 3,305 | 3,305 |
| 100 Recheck | 2,202 | 3,216 | 3,216 | 3,165 | 3,303 | 3,305 | 3,305 |
| 1,000 Recheck | 2,202 | 3,216 | 3,216 | 3,188 | 3,294 | 3,361 | 3,361 |
| 10,000 Recheck | 2,202 | 3,216 | 3,216 | 3,175 | 3,280 | 3,360 | 3,360 |

Of 4,096, the immediate calibration gain explains 954 of 1,159
new hits on Latch and 1,014 of 1,158 on Recheck. The remaining
gain after calibration is 5.00 and 3.52 points. Matched old
replay and withholding from 16 keep the original scores. Through
8, no changed case reached 90%. Three Latch and one Recheck
crossed at 16 under Live. 13 and 15 stayed censored above 32,
giving capped means 29 and 31. With a structural rebuild every
case crossed by 32. Keep, Invert and Route crossed at 0, 1 and
2 respectively. More practice is not uniformly better.

## Outside the main comparisons

* [Training](review/outlook_check.md) reused 10,000 earlier
  purchase pairs. The new 10.24 million candidate forecasts
  took 10.57 CPU s. Additional fitting under both conventions
  and the shifted and interrupted comparisons took 3.47 CPU s
  in the internal block timers. The corrected live cost fit
  used 0.59 of that, about 0.14 s per application when the fit and
  its 10.57 s of prior sampling are spread over 80 applications. Original data collection and older
  buyer costs are recorded [separately](paired.md).
* New direct-first purchases used 2,560 replies and 5,932
  deliveries. Purchase and conventional selection took 78.32
  CPU s, grading 32.95. Across all five buyer histories,
  119.90 CPU s went to the marginal and direct agreement
  comparisons and 625.94 to deployment. The latter two totals
  are 132.94 and 767.48 seconds summed wall time across
  overlapping workers. Exact direct agreement accounts for
  10.39 CPU s. Additional early grading cost 46.09 CPU s.
* The late comparison took 122.27 CPU s plus 5.17 for the
  correction. The transfer diagnostic used 512 replies and
  896 deliveries with 640 fits in 60.33 CPU s. The payload
  costs twelve bytes per intact transfer. Donor discovery
  reuses the Seek constructions already included above. If
  rebuilt from scratch each also needs its original acquisition
  and ranking. The transfer adapter recomputes distances for
  every arm, including no fragment.
* Timers vary by stage. Design, build, raw record compression,
  staging and independent replay are outside case totals. These
  figures cannot establish total efficiency or a deployment
  speed guarantee.

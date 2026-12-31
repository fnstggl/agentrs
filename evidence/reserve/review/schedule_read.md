# Placement and retained alternatives on four learned schedules

Independent development readback. Run from the evidence directory with the [earlier matcher](guided_read.md) and the local regenerated numeric parameters.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared reserve/review/guided_decisions.cpp -o work/.cache/reserve_decisions.so
python -B -m unittest reserve.review.test_schedule_read
python -B -m reserve.review.schedule_read --frozen work/.cache/reserve/frozen
```

The last command reproduces schedule_read.json. Add --buyers two to restrict it to the named primary schedule. Omitting --frozen permits public replay with the limited guide checks described in guided_read.md.

## Coverage

I take the inquiry choices as given, inspect each commitment and recorded argmax, and reconstruct the physical outcomes, codes and tariffs on the observed inputs. Buyer consistency on a common observation prefix is checked within a history because the frozen purchase rule can differ across the eight histories. The first two words coincide on the structural pair. The third is fixed and its second output separates their admissions. I do not independently regenerate the candidate acquisition menu or fit its regression here.

I reuse the earlier [Hall and finite behavior checks](hall.md), integer execution and grade reader, [charge checks](bench_search.md), [guided selection](guided_read.md) and [switch reader](switch_check.md). The fitted programs include the starting and privileged cases, both ordinary and longer search choices, the template fallback, seven guided variants with two extra ranking controls, and four second-stage methods. The third word differs from the specialized Atlas discovery strip so Atlas falls back to ordinary fitting. The script checks its byte identity. Each second-stage comparison uses the verified first-stage archives from that same schedule and includes the originating fit and emission in its charges. All choices are tied to their proper purchased histories. This audit covers retained banks and their selection. It does not simulate every stochastic search path, claim a complete search or authenticate the clocks.

## Hindsight

For both structural laws I replay every retained member of the seven first-stage and four block-method banks on paid and scored inputs. For each response value I compute the signed majority of the paid displayed labels, resolving ties by identity. This discrete head is fitted at 16 and again at 32 on the unchanged 16 programs. The separate cold bank is fitted at 32. An independent Hall replay checks each minimum-error member. Exact equivalence uses all sessions. The Real and Flat tables are compared with each published support archive including every candidate error, winner, alternative and exact index.

These maxima let the scorer pick directly by held answers after deployment, once per installation. Each is only an upper limit for choosing among the retained graphs with the stated calibration and scoring law. They give neither an attainable online rule nor a bound on unseen programs.

In each buyer entry the summary triples are ordered 16 freeze, 32 refit, cold 32. Start and oracle repeat their 32 score in the last position. The coverage metrics have the same three rows. Each row contains seven integers in order.

1. Total retained entries.
2. Number of banks containing at least one exact all-session behavior.
3. Number of exact all-session selections.
4. Scored errors of the chosen graph.
5. Fewest errors with hindsight restricted to minimum paid deficit.
6. Fewest errors with unrestricted member hindsight.
7. Number of banks whose best graph reaches .97.

Each error total covers 24,576 decisions over eight installations of one policy. Histories recur across the four schedules and across methods. The cpu fields sum recorded path charges by arm family, including separately priced reuse of parent work. These additions do not estimate elapsed CPU of an implementation sharing search. Local counts refer to named one-edge replacements or two-class swaps around the actual assignment.

## Result and union test

I replayed 6,400 programs, 9,760 grades and 78,133 retained entries across controls and structural cases. Each of the four schedules passed eligibility on every record. Peak recorded path CPU was 3.339 seconds rounded up and peak recorded footprint was 66,536 KiB. All 320 flat comparisons and 640 Atlas fallbacks matched their ordinary counterparts. Deep at 32 recovered all eight exact Fill behaviors on every schedule. No frozen Reserve entry in any of the eleven bank families on these four tapes scored .97 on its case.

As a stronger diagnostic, run `python -B -m reserve.review.schedule_union` to reproduce schedule_union.json. For each installation independently it takes the union of all eleven retained banks at 16, deduplicates literally identical assignments within that installation and lets the scorer select any member by its goal labels. Each selected minimum is independently replayed by the Hall evaluator. Source names are the first listing of the maximizing assignment in bank traversal order. No cross-schedule sharing occurs. This test excludes unreported candidates and does not assume that a buyer can afford, or know how, to select that member.

| Schedule | Joint Reserve | Union Reserve | Joint Fill | Union Fill |
|---|---:|---:|---:|---:|
| Two | .924967 | .939006 | .919474 | .976969 |
| One | .921102 | .938029 | .923584 | .967367 |
| Blind | .918945 | .931885 | .946045 | .992676 |
| Shuffle | .923787 | .937988 | .918579 | .949544 |

For Two the Reserve union still loses 1,499 decisions. The Fill union loses 566. Joint's respective banks alone would lose 1,656 and 1,550 at best. These are finite, post hoc placement results. They do not identify an optimal inquiry rule.

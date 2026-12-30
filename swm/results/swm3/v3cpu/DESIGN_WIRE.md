# Matched wirings: do eight more labels change the graph for the better? (`wirings.py run/read`, public set `WIRE2.npz`; written 12:57 UTC 2026-12-30, before the run; three pairs were run once to see that the program works)

**Set.** 59 pairs with the same first eight labels: 33 wired otherwise, 26 null pairs (both sides the same). 34 families. Answers are in the public file, so this is practice, not a sealed test.

**Question.** After eight labels both sides must get the same forecast. Labels 9 to 16 tell the wirings apart. Does a graph locked at 16 beat the graph locked at 8 when *both* are read with the same 16 and 32 labels, and does it matter whether the learner starts its search anew or goes on from what it held?

**Two explanations of a poor use of further labels.**
- *(a) What was held binds:* the right graph is not among the twelve kept at eight labels, and single steps do not reach it. Then searching anew beats going on, on pairs wired otherwise, and not on null pairs.
- *(b) The evidence is too thin or the language cannot say the law:* then both are alike and the graph locked at 16 is no nearer to its own wiring than to the twin's.

**Falsifier.** On pairs wired otherwise, own: locked at 16 over locked at 8, read with 16: lower bound at or below zero. Then the learner makes no shown use of the eight labels for its graph.

**Rivals with the same reader:** languages from alien finds, a person's, untaught curves, and the fixed list of 1,260 programs (review R000104). Languages of the fold that never met the family; families outside volume I use fold 0, whose finds are all from volume I.

**My expectation.** Graph changed for the better: yes, about +.15 read with 16. Anew over going on: +.02 to +.06, interval open. Own over the fixed list: yes. Own over alien: not shown.

## Changed 13:37 UTC 2026-12-30 after review R000105, before the run (nothing but the three trial pairs was ever computed)

The reviewer found three faults, all confirmed in my code: (1) the fixed rival read columns put on one scale each, which says another product; (2) "going on" differed from "anew" in its *moves* as well as in what it held (exchanges on, pairs beside the best off), so a gap could not be laid on what was held; (3) the checker let an export pass in which forecasts, rows, bills or graphs were missing. Repaired: the fixed rival reads the raw columns, its number is put on one scale afterwards from the pool only; the checker asks for all five fields of every arm and refuses arms of one state with different first forecasts or rows; my own run has to pass it.

**Arms of my learner after labels 9 to 16** (own language; each looks at exactly as many further expressions as the ordinary restart on that problem, rejected ones included):

| Arm | what was held at 8 | put forward anew | exchanges | new labels |
| --- | --- | --- | --- | --- |
| restart (ordinary) | no | yes | no | yes |
| empty | no | yes | yes | yes |
| carried | yes | yes | yes | yes |
| carried, nothing put forward anew | yes | no | yes | yes |
| same eight labels, more search | yes | yes | yes | **no** |

*What was held* = carried over empty. *New labels* = carried over "same eight labels, more search" (this replaces the falsifier above, which did not match the work). *Fresh proposals* = carried over "nothing put forward anew". *Exchanges* = empty over restart.

**Falsifiers.** New labels: lower bound (families, one graph, read with 16) at or below zero on pairs wired otherwise. Retention: if carried and empty are alike, no explanation by what was held is kept, in either direction, and the simpler ordinary restart stays. Null pairs: no arm may lose more than .02 by its extra work.

**Expectation now.** New labels +.10 to +.20. Carried against empty: within .02, interval across zero (at equal moves a beam of twelve is found again in seconds). Then the plain restart stays my learner.

## Changed again 14:09 UTC 2026-12-30 after review R000106, still before the run

The reviewer found that the arm without new labels got its *amount of work* from the search with sixteen labels, so later labels could reach it. Confirmed. Now:

- **The cap is known before a ninth label is:** as many further candidates as the common search on the first eight labels looked at. The ordinary restart, which ends by itself, stays beside the capped arms and is not used for the claim about new labels. New arm: "empty, no exchanges" at the cap.
- **Test:** with labels 9 to 512 of a side shuffled, everything locked on eight labels (graph, proposals, work, number) stays the same to the bit; the capped arms look at the same count.
- **Further arms:** *labels 9 to 16 of the twin* (rows and first eight labels are the same, so the twin's locked graph, fitted on this side's labels, is exactly the fork with the new labels exchanged); *two wires exchanged* (the exchange that changes the number most; if none does, one wire to an unused column); *written in another order* (sham); *restored* from its text; ordinary restart on all 32.
- **Tape:** every arm says which 32 rows it used and how many were open when it locked. The checker asks for forecasts of all 512 questions and refuses an arm that locked on eight labels and yet differs between twins.

**Falsifiers in numbers** (families, one graph, read with 16 *and* with 32, wired otherwise): carried over "same eight labels", over the twin's labels, over the exchanged wires: lower bounds above zero; sham within .002; restored to the bit; null pairs: carried not worse than "same eight labels" by more than .02 on average. Any of these missed: no claim that new labels change the graph for the better.

## Outcome (15:50 UTC 2026-12-30; `WIRE2_cpu.json`; export passes `wirings.py check`: "complete"; public practice set, one run)

33 pairs wired otherwise, 30 families; one graph; differences read with 16 and with 32 labels, intervals over families.

| Question | with 16 | with 32 | |
| --- | --- | --- | --- |
| eight new labels (over the same work without them) | +.205 [.092, .319] | +.210 [.110, .310] | holds |
| over the twin's labels 9 to 16 | +.326 [.164, .487] | +.323 [.177, .469] | holds |
| over two wires exchanged | +.277 [.143, .411] | +.301 [.170, .431] | holds |
| sham, restored | 0, to the bit | 0, to the bit | holds |
| **what was held at eight labels** (over empty, same moves and work) | -.002 [-.009, .005] | -.004 [-.012, .005] | **nothing** |
| proposals put forward anew | +.015 [-.011, .041] | -.008 [-.026, .009] | nothing |
| exchanges | +.003 [-.008, .015] | +.005 [-.006, .017] | nothing |
| more search on the same eight labels | -.003 [-.009, .003] | -.009 [-.022, .003] | nothing |
| own language over alien | -.003 [-.034, .028] | -.009 [-.032, .014] | **not shown** |
| over a person's | +.037 [.003, .071] | +.030 [.000, .060] | small |
| over untaught curves | +.096 [.040, .152] | +.079 [.035, .123] | holds |
| over the fixed list of 1,260 (raw) | +.454 [.294, .614] | +.364 [.206, .522] | holds |

The graph is nearer to its own wiring than to the twin's in 50% of the sides at 8 labels (it has to be), 83% at 16, 91% at 32; with the twin's labels 17%. Null pairs: carried is not worse than any arm.

**Reading.** New labels change the graph, for the better, and because of the right labels. What was held is no part of that: at equal moves and work a fresh search finds the same. The explanation "the state held at eight labels binds" is dropped *for this learner*, in both directions; the ordinary restart stays, being simpler. The lead of the own over the alien language, seen on new formulas, is not seen here: which wires go where is decided by the labels, not by the language. By the reviewer's rule (above zero over *each* rival) this is no credit for experience. Expected: new labels +.10 to +.20 (a little more came), carried against empty within .02 (yes), own over alien not shown (yes).

**Two bills, not one** (added 16:21 UTC 2026-12-30, review R000107). The counts above are all-in: every arm paid the common search on eight labels, also those that never use it. Without it (what the tape alone costs), thousands of candidates on pairs wired otherwise: ordinary restart on 16 153, restart on 32 170, empty 122 (its cap); carried and "nothing put forward anew" need the first pass and stay at 244. So the restart is also the *cheaper* way unless a forecast after eight labels was wanted anyway. Counts are not seconds. No further round on this proxy.

# Results of v3 on the A40: what stands

Development results: synthetic problems with 2048 labelled rows, one training seed for most parts, 64 targets each (seed 61) unless noted. Lower is better. Nothing here is registered; the sealed mechanisms have not been opened. History, rules written before each run and errata: `LEDGER.md`; records: `RESULTS.jsonl`.

## 1. Absolute quality

| Learner | new mechanisms | known mechanisms | operations a problem (10^12) |
|---|---|---|---|
| Transformers tuned on practice problems, four of them (`usu1`) | **.434** | .308 | 13.5 to 14.3 |
| Graph search from found first graphs, tuned rule (*always*, `are6`) | .457 | **.282** | .24 |
| Best single conventional network of a small purse, trained once (`usu3`) | .467 | .375 | below .21 |
| Graph and learning rule searched together (*coupled*, `are6`) | .475 | .314 | .24 |
| Conventional portfolio planned for our purse (`usu3`) | .483 | .359 | .21 |
| Graph search with the ordinary rule of all earlier v3 rounds (`are6`) | .501 | .346 | .24 |

- **New mechanisms: no gain in absolute quality.** At equal operations *always* is not shown to be ahead of one small conventional network (+.011 [-.014, .035]); a tuned portfolio at 56 times the operations is ahead or level (+.023 [-.010, .057]).
- **Known mechanisms** (those on which the first graphs were found): ahead at equal operations (+.093 [.057, .130] over the best single network, +.077 [.041, .113] over the portfolio), level with the tuned portfolio at a sixtieth of its operations (+.026 [-.011, .063]).
- The lower bound from label noise is about .15 on new mechanisms. Everybody is far from it.
- The learning rule of *always* was tuned by the engineer (me) on practice problems. It is not a discovery of the system.

## 2. What the system's own parts add, measured in the paid loop

| Part | Effect | Status |
|---|---|---|
| First graphs found by research on other practice problems, against the old 64 (`are2`, old rule) | new +.038 [.011, .065], known +.024 [.007, .041] | holds; not yet repeated under the tuned rule |
| Found against merely kept graphs | - | withdrawn (fault in the control) |
| Search of graph and rule together, against rule alone | -.000 | no effect |
| Choosing among chance children by a trained investigator | .000 [-.002, .002] | closed |
| Editor that writes from errors, taught by forecasts (`are5`) | -.012 [-.024, .001] | closed |
| Choosing the kind of graph from a few paid outcomes (`chg0`) | -.006 [-.014, .002] | closed |
| Weights carried from practice problems (`sta0`) | -.010 [-.037, .018] | closed for one donor chosen by chance |
| Reader with a share of random answers (`are8`) | +.005 [-.006, .016] | rule not met |

**So far no trained investigator beats plain evolution in this loop, and no recursive improvement of the integrated investigator has been shown.** The registered weak recursion of v2 ended with "no recursive improvement"; the registered main one is running and unread.

## 3. Open

- Finding or fitting: would the loop do better with the right graph handed to it? (`lim0`, privileged, running)
- Edited graphs or mixture? (`edi0`, R000044/F91, running)

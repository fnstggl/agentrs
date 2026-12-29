# Later observations can repair structure. Search state still ties a restart

[Plan](reopen_plan.md) and [editor](lab/witness.py) committed as 4517b28b7faaed9db47387a978da3a9f943adb15 before this reanalysis of previously inspected traces. [Runner](lab/reopen.py) · [Verifier](lab/check_reopen.py) · [All effects and costs](reopen_summary.json) · [First of eight logs](reopen_0.jsonl)

The previous screen's graph was frozen at trace 16. Even with fresh outputs it contradicted observations at 32 on 26/128 compound problems and 97/128 hidden-state problems. Give the same trajectories to a different, hand-designed editor. Its first counterexample must have at least one incorrect transition on the path if its current lamp hypothesis holds. It proposes changing each compatible binding or copying a state, checks the new predictions against observed prefixes, and commits the first consistent candidate by edit cost. A solver can hit its limit. All final labels are fit anew.

| Terminal accuracy with fresh 32-trace readout | Two redirects | Hidden state |
|---|---:|---:|
| Original locked | .97921 | .89394 |
| Replace only on contradiction | .99852 | .97493 |
| Repeat the first 16 for structural search | .99307 | .94285 |
| 16 new for structural search | .99815 | .97763 |
| Same editor from scratch, 32 | .99815 | .97763 |
| Twice the search cap from scratch | .99815 | .97763 |
| Independent merger from scratch | .99815 | .94717 |

The guarded replacement improved 26 and 96, harmed zero and one (hidden-state seed 760403). Paired gains .01931 [.01206,.02604] and .08099 [.07368,.08856]. Cutting one emitted binding reduced terminal scores to .83200 and .83886. Restoration recovered both, although this cut includes the initial edits as well as any later revisions. Unchanged and relabel controls remained perfect and unchanged. The cleanest evidence effect holds the editor and final fit constant. Showing new observations to the editor instead of repeats gained .00507 [.00229,.00800] and .03478 [.02683,.04151]. Word lengths and actual work vary. No equal-compute claim.

**What this buys.** On hidden-state tasks all-word equivalence rose from 11/128 locked to 62 guarded, 65 with unconditional synthesis, versus 24 with replay. All 128 unconditional outputs match every observed prefix. Of 63 still wrong on other inputs, 60 had multiple candidate solutions, potentially including different encodings of the same behavior. Only future distinguishing tests can tell which alternatives matter. The restart and doubled restart emitted the identical graph to warm search in every case. Retained candidates added no demonstrated value. Use cold synthesis as incumbent and drop further retention tuning on this proxy. E remains held.

**Limits.** One prior trajectory per case from the live buyer, no further choices tested here. New solver inherits source lamps while searching and allows one copy. The controls include global relabeling but no concurrent arbitrary relabel plus structural change. Nested search expanded 229,439 warm vs 228,844 cold candidates, hitting the 3,000 expansion cap on 50/128 for both. The 32-trace search cost 3.03 s CPU warm, 2.76 cold, 3.39 double and .98 independent across 128 hidden-state cases, excluding original acquisition, earlier search, fitting and auditing. The warm path also spent 2.40 s on its first stage. No all-in advantage. Timings are particular to this development host.

From evidence/ the commands below check all 512 committed rows. For regeneration run python -m lab.reopen . I for I=0..7 into fresh files elsewhere.

```sh
python -m lab.check_reopen . .
python -m lab.reopen . | cmp reopen_summary.json -
```

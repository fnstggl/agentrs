# The code helped, but practice did not beat a simple calibration

[Plan](meter_plan.md) · [Trial writer](lab/meter_study.py) · [Independent reconstruction](lab/meter_verify.py) · [Paired analysis](lab/meter_report.py) · [Numerical report](meter_results.json)

G2 fails. We gave the cold reader the **same observations** as the live investigator. It often solved more problems despite rebuilding its graph. Independently of the buyer, learning the representation from previous episodes made it easier to generate graphs than taking the display literally. The effect disappeared against two controls that use the recipient alone.

## What the current program did

The input stream contains commands and a displayed symbol after each command, including reset. The reader tries to explain the effect of each command with a hidden mode and a reversible display transformation. It learns that transformation from previous streams, assigns observed prefixes to compatible modes, adds modes when histories conflict and compiles reachable pairs of mode and display to a single executable graph. Forecasters vote over 32 random questions, with a hand-written disagreement score and a positive purchase bias. It always buys all eight offered rounds. No learned stopping or trained blind strategy is established here.

Accuracy on the last display after 14 commands. Each device has 2,048 fresh evaluation sequences. There are 32 devices per row, grouped by eight histories. At 32 the live graph is frozen and its readout is refitted. Cold 32 gets to rebuild. The 16-word comparisons also freeze and refit at 32 in the full report.

| Device | Live 16 | Same code rebuilt 16 | Cold cycle 16 | Live refit 32 | Same code rebuilt 32 | Cold cycle 32 |
|---|---:|---:|---:|---:|---:|---:|
| CSV | 66.0% | 71.2% | 73.1% | 67.3% | 78.2% | 81.6% |
| Lines | 81.9% | 81.9% | 100% | 82.0% | 81.4% | 100% |
| Runs | 89.1% | 93.1% | 93.1% | 89.2% | 99.9% | 99.9% |
| Keep | 100% | 100% | 100% | 100% | 100% | 100% |
| Relabel | 100% | 100% | 100% | 100% | 100% | 100% |

The live graph matters. Reversing one recorded edge at 16 cost 21.69 points on CSV and 25.55 on lines, with paired 95% intervals [14.37, 28.27] and [13.87, 36.27]. Restoration recovered every recorded prediction score. The cut can also hurt a trivial solution on keep, so this alone cannot establish invention. On CSV the live reader lost 5.17 points [1.41, 9.61] to a cold solve with its own coding rule at 16 and 14.36 points [3.35, 22.65] to a fresh cycle solve at 32. The paired intervals resample eight whole histories. Scores on stress words, disagreement cuts, blind coverage, frozen search and replay, and costs by arm are in the report. The fixed library is weak on both parsers. On runs, state merging achieved 98.2% at 16.

## Where the loss arose

Against literal symbols, the prior raised the best accuracy available among the first 16 cold proposals by 54.35 points on CSV and 35.89 on lines, counting empty proposals as zero. Against the simple cycle, those gains were −1.14 [−11.59, 10.38] and −22.77 [−53.59, 0.00]. For the chosen graph they were −1.92 [−8.60, 4.97] and −18.10 [−44.24, 0.00]. Local alignment also defeated the required positive lower bounds. The automatic gate declined transfer on all runs devices, so the registered harm comparison versus literal was exactly zero.

On lines all six empty prior panels arose in histories 0 and 5. These are exactly the two histories in which eight encodings tied for best on practice and the code took the first. On CSV the live reader found no graph nine times, versus three empty panels at the same total expansion ceiling in cold search with the same code. Each live search is capped at 200 expansions before restarting, including the final search. Cold search can spend 1,800 at once. A fixed replay of the live policy reconstructs its output exactly. On CSV the live searches together used 34,336 expansions versus 28,786 in cold active and 25,169 in cold cycle. The shared ceilings do not imply equal compute. Rejected proposals and CPU times are recorded, but the latter exclude some setup and evaluation. No efficiency claim.

The meter data test a hand-designed measurement channel. The [paired sensor intervention](meter_transport.md) shows how a change of display can erase the apparent benefit. The next diagnostic isolates loss of tied hypotheses and fragmentation of search. This is development evidence only. Keep stages E through H gated.

## Provenance

The initial logging exception and practice headers remain in meter_aborted.jsonl. The first invocation after the correction lost its temporary directory when the executor disconnected. Its completion is unknown. No records from it were available to combine or select. The complete replacement run used the same frozen code (83e3c1a12a1d069118e97b903d1522f6612e8170), seeds and recipients, with a new output directory. Each of the 160 trials and both live refits passed the separate checker, including isolated execution of 320 exports. The checker uses the same host and interpreter and independent forecast and score reconstruction. It does not constitute independent external replication.

From evidence/, first check the SHA-256 of the decoded archive against 0cd750fb528322f5b4277856ab4c83afcbe64ca92ce55d04b79abe0744c3bb46. Only these 16 public JSONL records are in the tar file.

```sh
d=$(mktemp -d)
cat meter_archive.txz.b64.* | base64 -d > "$d/data.txz"
sha256sum "$d/data.txz"
tar -C "$d" -xJf "$d/data.txz"
python -m lab.meter_report "$d" | cmp - meter_results.json
v=$(mktemp -d)
cp "$d"/trial*.jsonl "$v"
for i in $(seq 0 7); do
  python -m lab.meter_verify "$v" "$i" && cmp "$d/scores$i.jsonl" "$v/scores$i.jsonl" || exit 1
done
# Optional regeneration into an empty directory. Timings will differ.
w=$(mktemp -d)
for i in $(seq 0 7); do python -m lab.meter_study "$w" "$i" || exit 1; done
```

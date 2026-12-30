# Conditional explanations improve early prediction, then lose to rebuilding

[Registered design](https://github.com/fnstggl/agentrs/blob/9ff17edb57f3c5d99e24a66b9282f811da50da9c/evidence/growing_plan.md) · [First panel](layer_decision.md) · [All registered statistics](growing_results.json) · [Retrospective checks](growing_checks.json) · [Ambiguity counts](growing_oracle.json)

**Hold G2. Retire this source after two panels.** Two diagnostic predictions succeeded, but the gate requires beating strong restarts at both caps. The old minimal-support filter can miss an input that matters only in one context. The new learner retains possible conditional subprograms until refuted, forecasts where they disagree, and buys eight tests. At 16 it exports a single most probable tree. Its signs are erased and its leaf votes are fitted from scratch at each cap. The graph chosen at 16 stays fixed for 32. There is no learned stopping decision here.

Eight fresh histories, each with four jobs in each of five conditions. The jobs use real Python option resolution under synthetic hidden wiring. The first eight observations and final sixteen are shared. Methods with their own buyer can differ on observations 9 through 16. Accuracy is percent across all 4096 inputs per job, including observations. Combined settings are the held-out composition. Intervals are paired percentile bootstraps over the eight histories, 20000 draws. These are development data, with few independent groups. Secondary comparisons are exploratory.

| Combined settings, 32 jobs | 16 | 32 |
|---|---:|---:|
| Previous buyer and graph, run anew |64.94|65.87|
| Trained blind schedule, new inference |71.48|71.29|
| New learner without practice |67.77|68.46|
| New learner |77.64|77.64|
| New learner with extra branches |77.64|79.15|
| Shortest consistent tree, rebuilt on live data |72.27|93.65|
| Conditional model, rebuilt on live data |77.64|95.70|

At 16 the registered difference over the shortest tree was +5.37 points [3.13,8.40]. The difference over the previous algorithm was +12.70 [7.57,17.63], and over the trained blind schedule +6.15 [0.78,11.04]. Choosing the first offer instead cost 8.59 points. Bypassing the deployed root cost 12.60 points. Restoring the saved tree and refitting recovered the original output. This cut shows that the root mattered, without isolating any advantage over a restart.

The expanded tree preserved mean accuracy at 16 and gained 1.51 [0.83,2.25] points at 32. It still lost by 16.55 [12.55,21.00] to rebuilding. Both live trees were perfect on only 4 of 32 combined jobs after refit. Rebuilding was perfect on 23. For the individual configuration and command layers the live scores at 16 were 100 and 99.22, reaching 100 each at 32. The unchanged and inverted controls stayed at 100.

## Where the gain came from

The grammar and information criterion were supplied. The only learned quantities were split and sign probabilities. Every history selected (.35,.9) from 16 prior settings using 512 past observations. The untrained default was (.35,.5). On identical live data, changing only sign probability to .5 gave 69.53 at 16. A retrospective .1 gave 64.84. Fixing (.35,.9) recreated every live graph at 16. A preference for positive wires explains this practice effect. The algorithm has not demonstrated discovery of a new procedure.

## Why the graph cannot recover

Even an evaluator assigning optimal labels to every frozen leaf using all test answers reaches only 78.81% on the original tree and 82.57% on the expanded tree. No improvement to fitting alone can reach 95.70%. The graph maps configurations requiring different answers to the same leaf.

I counted compatible circuits after each purchase block, offline. Even knowing the exact five-input cascade form, but without wiring conventions, the live observations singled out one circuit on 0, 2 and 22 of 32 jobs at 8, 16 and 32. At 16 the median was 12 compatible circuits. Granting extra knowledge about the two input banks and their aliasing changed the unique counts to 0, 20 and 29. Even with the limited template knowledge, at 32 there were 18 unambiguous cases whose frozen tree could never be perfect. These counts depend on the candidate family. The privileged analysis supplies no information to the learner.

## The stronger library wins

The original two-input library scored 63.09 and 67.77 on the same combined transcripts. After grading, I also supplied a library of literal, one-override and two-override circuits in every wiring, with positive value inputs in the override circuits. This exploits knowledge of the task design. It takes no family ID, and keeps the first consistent shortest form in lexical order. Pick once at 16, erase labels, refit exactly like live. It gets **84.77 and 85.16**. Live trails by 7.13 [2.34,12.11] and 7.52 [3.03,11.82] points. Reselecting at 32 gives 97.85. These are retrospective diagnostics with unmatched compute. Keep this library as the incumbent for these tasks. No causal advantage over it is established.

Excluding every purchased input at both caps produces the same conclusion. Live gets 77.54 and 77.54, expanded 77.54 and 79.05, the frozen library 84.69 and 85.08, batch conditional 77.54 and 95.67. The live evidence can be valuable even when the learning procedure using it is replaceable.

## Audit and disposition

Acquisition code unchanged since registration. During acquisition I separated the first-offer score (buy_cut) from the root bypass (cut), which collided in the pilot grader. The archived pilot cut key is unreliable. The first complete grading attempt then failed because a consistency assertion indexed a scalar instead of the expanded artifact. Corrected the assertion, added a regression test, and regraded the same saved files. No discarded jobs. The new checks rebuilt the calibrated priors, matched opening hypotheses across live, blind and first-offer buyers, reconstructed offers, predictions, selected actions and intermediate graphs for all four conditional buyers, and verified both expanded restarts. Active offers and blind scripts need not coincide. The archived rows are the source of replies. Grading checks the real API on all combinations of potentially relevant inputs and broadcasts over unused bits. A second VM executes all 4096 inputs. Another 640 standard VM loads each ran 32 probes in a fresh isolated Python process. Internal checks share the compiler and parts of inference. There was no external replication.

Recorded acquisition CPU including controls totaled 31.21 s, including 5.75 s for training both strategies and scripts. Live conditional acquisition after setup took 1.77 s, and rebuilding from supplied observations took 0.11 s at 16 and 0.17 s at 32. Timers omit different steps including expansion, grading and offline controls. No all-in efficiency claim.

This source is closed for development. Do not add another override rule. The next discriminating test is whether experience can induce reusable conditional structure when the marginal sign and split rates are held fixed. Carry the same generated structure to fresh recipients, scramble only its connections at fixed size, compare equal-practice cold search and identical purchases, then require the original G2 tests. [The chronological replay constraint](workflow_decision.md) still applies. Replaying identical updates within the full original work budget can always tie. This study independently fails against a different batch implementation and a stronger fixed library. Stages E through H remain gated.

## Reproduce

From evidence with Python 3.12 and NumPy 2.3.5, use an empty temporary directory. Summary arrays give mean, paired bootstrap endpoints and minimum history value. The archived run includes raw records and the complete corrected per-job grade. To acquire fresh logs, use python -m lab.growing_trial H EMPTY/H.jsonl for H from 86201 to 86208. Timings vary.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=$(mktemp -d)
cat layer2.txz.b64.* | base64 -d | tar -xJf - -C "$d"
python -m lab.growing_read "$d"/layer2/*.jsonl | cmp - "$d/growing.full"
python -m lab.growing_oracle "$d"/layer2/*.jsonl | cmp - growing_oracle.json
python -m lab.growing_checks "$d"/layer2/*.jsonl | cmp - growing_checks.json
python -m unittest test_growing
python roadmap.py next development.jsonl
```

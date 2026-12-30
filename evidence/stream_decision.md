# Useful state synthesis, failed G2

[Protocol before outcomes](https://github.com/fnstggl/agentrs/blob/b8107f1d4867e5867f51cfc48731a2cada394936/evidence/stream_plan.md) · [Panel](lab/stream_panel.py) · [Scores and intervals](stream_result.json) · [Independent score reconstruction](stream_check.json) · [Transcript bound](stream_bound.json) · [Probe commitment](https://github.com/fnstggl/agentrs/blob/810bb4ff4a35284eebe055c71453a65686a15a7b/evidence/stream_probe.md) · [Follow-up](stream_probe_result.json)

Eight practice histories, 128 paired sources, 512 synthetic devices. Repeated shapes leave only 34 distinct source structures up to renaming. Seven- or nine-state nested targets form the most informative 58. Terminal accuracy averages uniformly over all 268,435,456 length-14 inputs. Exact means every finite input including other lengths, by product automaton. Sequences include all intermediate lamps. At 16 the learner saw 128 commands and 144 labels. At 32 it saw 320 commands and 352 labels.

| Depth two | Accuracy | Exact out of 58 |
|---|---:|---:|
| Source fitted at 8 | .4876 | 0 |
| Fixed library at 16 | .8118 | 0 |
| No caller references, wider search | .7732 | 0 |
| Trained blind buyer | .8318 | 6 |
| Learned buyer and generated graph | .8907 | 16 |
| Cut one selected edge and refit | .7485 | 0 |
| Fixed disagreement buyer | .9166 | 23 |
| Timed restart on live data | .9107 | 19 |
| Original graph refitted at 32 | .8907 | 16 |
| New batch graph at 32 | .9953 | 55 |

The live graph beats the library by 7.89 points on this stratum (paired history 95% interval 5.09 to 10.43). It loses to the timed restart by 2.00 points (0.93 to 3.17) and to the fixed buyer by 2.60 points (0.21 to 5.16). Repeating the bootstrap over source shapes gives the same signs. Few histories, repeated grammars and many contrasts make these intervals exploratory. At 16 across all nesting, live .9487, library .9130, timed .9578. On escapes live ties both at .9846. At 32 the live graph gains nothing on either family. Keep and relabel are exact on 256/256 at both endpoints. Restoring the cut recovers every graph. All sixteen deep exact solutions bind an inferred instruction at more than one caller. The pointer operation, search language and transfer bias are supplied. The practice regression learns five coefficients for choosing a test. The results support useful generated wiring in that language. They do not show a superior learned search procedure.

## Which part failed?

The earlier [role editor](lab/roles.py) perturbed 384 candidates per round. It paid for size and occupied states in [rank](lab/registers.py) even when two different futures still fit a single address. It drew 48 random strings per purchase and reused the same beliefs for both members of a pair. If all leading programs make the same prediction, disagreement cannot select a useful counterexample. A perfect training fit cannot disprove their shared mistake.

Here [update](lab/stream_synth.py) commits to a bounded set of partial programs while consuming the current word. It may discard an earlier branching decision permanently. Reopening occurs only after the entire beam dies. The 16-sequence graph is then deliberately frozen. On depth two 57/58 fit every reply, **41 of those 57 are wrong**. One lost all survivors. A new display permutation does not change the result. At 32 only 17 graphs still fit. Refitting display labels cannot give one state two futures.

To separate data from search, an examiner reconstructed every law compatible with the public source and the held-out generator grammar, without reading seed-specific hidden choices. All 512 targets are in support. At 16, 39 of 44 nesting misses have a unique answer under that privileged grammar, including 38 perfect training fits. For escape, 15 of 18 misses remain ambiguous even under that restriction. At 32 all are identifiable in this grammar. The generic learner does not know those rules. Infinitely many programs outside the grammar can match any finite transcript.

## One paid counterexample, after the comparison

For all 512 records the follow-up committed candidate forecasts before opening an extra ten-command query and an independent random fork. No 17th example enters the gate. Of the 42 deep errors, deliberate challenges exposed 31 and random ones 10. Pooling existing solvers and single-edge changes still contained an exact answer on only 25/58. Reranking after the deliberate challenge got 22 exact versus 17 after random. Fresh generation on the same 17 words got 28 versus 18. This is a retrospective diagnostic with extra work. It motivates seeking a counterexample **inside** the original budget and reopening earlier state assignments before deployment.

## Verification and cost

All 1,024 live exports were run in isolated interpreters. The alternate backward count reproduced 3,840 score pairs and 22 recorded trajectories including forecasts. This is internal verification. The generation processes used 458.24 CPU seconds including practice, competitors and writing, with peak process RSS 39,548 KiB. Live acquisition used 29.32 seconds and its practice 7.62, timed restarts 41.30, fixed library 28.37. The timed arm finishes the last solve and gets at least the live acquisition CPU per instance. Live discarded 353,021 branches by width and counted 501,638 contradictions. The extra probe search alone used 143.63 seconds. Assessment, subprocesses, pilots and design are separate. No end-to-end efficiency claim. G2 remains open. Keep E through H locked.

## Reproduction

From evidence/ with single-threaded BLAS and Python 3.12. The archive contains each practice header, every case and bill and each grade, including failed solutions. Archive SHA-256 a2047ce809528785710c330e5a3c5284a9e55a3138da6b469d862ecb6c5c63f5.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=$(mktemp -d)
cat stream_archive.txz.b64.* | base64 -d | tar -xJ -C "$d"
python -m lab.stream_report "$d" | cmp - stream_result.json
python -m lab.stream_crosscheck "$d" | cmp - stream_check.json
python -m lab.stream_bound "$d"/panel?.jsonl | cmp - stream_bound.json
python -m lab.stream_outcomes | cmp - stream_probe_result.json
python -m lab.stream_answer "$d" "$d/reopen.jsonl"
python -m unittest test_stream_edit test_stream_synth test_stream_batch test_stream_library test_stream_verify test_stream_bound test_structure_gate
python roadmap.py next development.jsonl
```

To regenerate use lab.stream_panel for each history and then lab.stream_panel verify on its file. Process timings and the timed restart can change. Regenerate the questions with lab.stream_probe on the archived histories. Timings are the only expected differences on those inputs.

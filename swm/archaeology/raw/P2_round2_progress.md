# Round-2 progress (durable state; integration and learning-loop team)

Updated: 2026-12-11 00:32 UTC. Plain facts only; each line says what is Verified.

## State at resume (2026-12-11 00:30 UTC, after a usage-limit stop at about 12:21 UTC on 12-10 and a container restart)
- Snapshot: /home/user/swm_ext/p2_snapshots/r2_940c21a3f880 (frozen, committed 4ee6ede).
- launch.log: I, H2-learn, H2-label, E, A, B ended rc 0. G started 12:05:46, no end line (interrupted).
- Ledger (Verified 00:31): AR2 $3.0344, BR2 $0.0660, ER2 $2.0988, GR2 $0.4429 (to 12:21:21), HR2 $0.4314,
  IR2 $0.1011; total R2 $6.1746 of $12.00. Peak-hour calls 0 on every run id.
- Pending: G-R2 (resume or restart), packaging, H2 gold hash -> coordinator commit -> H2-measure, results files.

## Log
- 00:40 G-R2: the frozen driver cannot resume G (Bundle(resume=False) wipes round2/G/ab_live; no per-unit resume) ->
  restart needed. Partial: 53/105 raw probe execs done, $0.4429. Restart estimate $0.82-$0.88 vs remaining cap
  $0.877 (run id GR2_20261210, relaunch with --date 20261210). Reported to coordinator as borderline; WAITING for
  their decision (a: restart within cap / b: they raise cap / c: resume amendment). No G call made.
- 00:40 H2 gold.json sha256 fe5a64ed03d825f5f422b3bf5b3cbd0b17697b3b7434eed3f19947a17ade4df4 (= label.json) sent to
  coordinator for commit. H2-measure WAITS for their commit confirmation; run with --date 20261210, off-peak only.
- 00:45 Coordinator decisions (4928e67): G-R2 option (b): full restart, cap $1.45 on the SAME run id (--date
  20261210), lead deviation; start 04:00:30, hard stop 05:55, NEVER relaunch (report incomplete instead).
  H2 gold committed (fe5a64ed..df4 confirmed); H2-measure may run 04:00:30+, --date 20261210, cap $2.51, stop by 05:55.
- 00:47 Moved interrupted G bundle: round2/G -> round2/G_interrupted_20261210/ ; logs/G.log ->
  logs/G_interrupted_20261210.log.
- Task-text check (word 8-grams vs episode instructions): learner_calls.jsonl quotes instructions heavily (A 6265,
  E 26929 8-grams); commits.txt and steps.jsonl a few fragments; summaries, B probe_predictions, E chain_instances,
  H2 gold/label/learn, I digests: 0. -> plain-commit only the clean files; the rest go into tar.gz archives.

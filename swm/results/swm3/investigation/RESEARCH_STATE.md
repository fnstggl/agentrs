# State of the v2 track

Updated 2026-12-27 08:20 UTC. Branch `claude/agentrs-rsi-v2`. The A40 worker runs the program since 07:00 UTC with a batched engine (`src/swm2/fleet`, `results/swm3/fleet/ENGINE.md`); a CPU worker does the inventor, the credit rule and memory on `claude/great-ptolemy-vzat1v` (`coordination/WORK_SPLIT.md`). Results of the A40: `results/swm3/fleet/RESULTS.md`, failures: `results/swm3/fleet/LEDGER.md`.

**Newest (development):** researchers with a guarded learning signal beat the strongest searched fixed rule with every one of 32 seeds at both step sizes, also on unfamiliar tables and functions; being shown another problem's training costs them about as much as the lead, whether any lead remains then is being measured on identical problems (R000007/F20). Next: confirmation with new seeds on untouched problems, preparation of the first editor, lineages (PREREG_RECURSION, amendment 6).

**Order of work (owner):** P0 nested learning loop, P1 learns from the results of its own changes, P2 transfer to unfamiliar targets, P3 frozen-ancestor experiment, then invention, reasoning, memory, scale.

| Level | Object | Code | Learns from |
|---|---|---|---|
| 1 TargetLearner | small networks on real tables and invented functions | `nested.Targets` | its training rows |
| 2 Researcher | constructs a stateful learning algorithm for a fresh network, may run trials | `nested.Researcher`, `research` | independent loss of the fresh network, through the trials (second derivatives) |
| 3 Improver | the same network, editing a researcher or an improver | `nested.modify`, `Pupil(deep=...)` | research performance of the edited researcher (first order through its practice) |
| ModelGenerator | recurrent transformer writing specialists' weights and rule | `investigator.py`, `nested.Maker` | independent loss of the specialists |
| IndependentEvaluator | unseen targets, digest of its own code | `nested.IndependentEvaluator`, `exam.py` | nothing |

**Strongest development results (one seed each, no claim):** failure-conditioned inventor beats random programs at equal evaluations by 0.86 log units on unseen structures; a policy pays for an experiment without immediate value (0.093, the privileged plan); programs with state keep their quality at eight times the length.

**Main negatives:** the researcher shows no investigation and ties with a fixed rule with early stopping (ledger V8); the sequence inventor ignores failure on unseen structures (V9); I0 is not yet a competent editor; reasoning depth is idle; the credit rule prefers what was best in hindsight when outcomes are uncertain (V10).

**Binding limits now:** (1) competence of the first editor, for the recursion test; (2) targets on which investigating is worth something, for the researcher.

**Next:** registered inventor seeds 1 to 4; preparation of I0 on lineages 100 to 102; headroom on more varied targets. Details and commands: `GPU_HANDOFF.md`, sections 5, 9, 13, 14.

**Resume:** `python experiments/swm3/handoff/verify.py UNPACKED_DIR`, then `run.py JOB...`. Claims are decided only by `python -m swm2.investigation.evidence`.

# REHAB-C-VERIFY index — independent review of REHAB-C's claims (DIRECTIVE Part 5 §33, Part 6)

Reviewer: REHAB-C-VERIFY (built nothing in REHAB-C). 2026-12-09 05:40-06:30 UTC. CPU 96, then 96 / 98 / 99 after the
coordinator widened the lane (~06:00Z); 1 thread per process, <= 3 processes. REHAB-C's running lanes (CPUs 52, 54, 55,
97, 100-103) were never signalled or written to; only DONE cells of theirs were read. Own code:
`reviews/repro/code/REHAB-C-VERIFY/` (never imports REHAB-C's analysis scripts; REHAB-C / REHAB-A agents and evaluator
imported read-only as the system under test). Own results: `results/cam_rehab/VERIFY-C/`. Registered experiments:
`experiments/CAM-REHAB-VC1` (before running), `CAM-REHAB-VC2` (before running), `CAM-REHAB-VC3` (follow-up, after VC1 was
read), registry `experiments/CAM-REHAB-VC/REGISTRY.jsonl` (clr.evalx.registry.append_event, hash-chained). Fresh seeds
100-119 (families 40-59). Runner fidelity: 3/3 REHAB-C cells reproduced bitwise before registration.

| # | claim (REHAB-C) | report | verdict | key numbers (95 % CI) |
|---|---|---|---|---|
| 1 | mech / mech_gated pass Level 6 on recurring, delayed: learned state beats its reset and memory-only kNN | `REHAB-C-VERIFY_MECH.md` | **REPRODUCED-WITH-NARROWER-SCOPE** | fresh: mech - kNN +0.25 [0.13, 0.37] / +0.40 [0.23, 0.57]; delayed: same planner + global linear ridge = mech (+0.01 [-0.06, 0.08]), memory-only kNN transitions pass Level 6 (+0.17 / +0.24); recurring: pooled models +0.01 vs kNN, mech's margin all in the older regime (+0.39 [0.25, 0.53] over a recency ridge, exploratory); markov: mech - kNN -0.16 [-0.24, -0.07] |
| 2 | no CAM-type neural learner beats both its initial parameters and kNN; markov cam_live +0.42 vs init, kNN +0.21 better | `REHAB-C-VERIFY_STAGEF.md` | **REPRODUCED-WITH-NARROWER-SCOPE** | exact re-derivation (+0.42 [0.29, 0.55], +0.21 [0.10, 0.31]), pairing and normalisation sound; REX delayed full-authority borderline on REHAB-C seeds (passes in raw return) but fails Level 6 everywhere on 20 fresh seeds (VC2); rehab n = 6-7 low power |
| 3 | betting gate withholds little (+0.05 markov n.s., +0.13 delayed) | `REHAB-C-VERIFY_STAGEF.md` | **REPRODUCED** (interpretation narrowed) | +0.05 [-0.02, 0.13]; delayed +0.12 [0.02, 0.23] (n = 20); small on markov because full authority is granted (9/20 identical) |
| 4 | family label withheld; no leaks | `REHAB-C-VERIFY_LEAKS.md` | **REPRODUCED-WITH-NARROWER-SCOPE** | family constant, no non-public keys, no outcome crossing; but regime id in EVALUATION episode ids (eval-r0/-r1) and training regime decodable from the counter (120/120); no arm reads ids |
| 5 | REX (v) archive deleted, (vi) fresh process: identical decisions 61/61 | `REHAB-C-VERIFY_REXPERSIST.md` | **REPRODUCED** (3/3 fresh cells, separate OS process) | caveat: persisted decisions depend on the kNN memories (emptying them changes 93-325 of 465-539 decisions) |
| 6 | C2: CAM drift directed, rehab / CAM displacement ~0.47-0.52 | `REHAB-C-VERIFY_C2DRIFT.md` | **REPRODUCED-WITH-NARROWER-SCOPE** | c +0.27, R 2.10, ratio 0.47 [0.43, 0.51] exact; sign-flip p 0.016-0.031/seed; not radial; but MSD exponent implemented (1.33) != registered single-origin (0.86 [0.70, 1.03]) |
| 7 | C0: 11-77 version switches even on stationary tasks | `REHAB-C-VERIFY_C0.md` | **REPRODUCED-WITH-NARROWER-SCOPE** | dev counts exact (stationary 0-41; 77 is LabWorld); fresh families: stationary 0-4 switches, 0/10 false recurrence; delayed would fail the gate |
| 8 | operator seals process-global RNGs and train/eval flags (REHAB-VERIFY corrections) | `REHAB-C-VERIFY_OPERATOR.md` | **REPRODUCED-WITH-NARROWER-SCOPE** | Python / numpy / torch RNG and 3 flag cases detected; test passes; NOT sealed in rehab: ctx / retr memories (prior moved by 0.50 undetected), store records, archive contents, model_init flag |

## Builder-versus-reviewer sign-off

| claim | builder statement (REHAB-C REPORT.md / KB_ENTRIES.md; builder agent ended, not re-signed) | reviewer |
|---|---|---|
| 1 | "Level 6 passes only for the mechanism-library arms … RES-E MechLearner's NIG statistics (not neural parameters) + a planner that parses the public typed goal vector" | signed for the numbers (fresh seeds); NOT signed for "learned state … beyond memory-only retrieval" on delayed (goal-parse planner + any dynamics model) or as task-general (markov reverses) |
| 2 | "no CAM-type neural learner … beats BOTH its own initial parameters and the kNN memory-only control … on any task / policy" | signed (re-derived exactly; confirmed for REX on fresh seeds), with the metric-sensitivity note |
| 3 | "authority withheld by the betting gate (existing CAM) +0.05 n.s. markov, +0.13 delayed" | signed |
| 4 | "family label withheld from every learner" | signed for the family label; NOT signed for "regime identifiable only from history" |
| 5 | "(v) … 61/61; (vi) … 61/61 (bitwise)" | signed (3/3 own fresh cells) |
| 6 | "existing CAM's parameter drift is directed … rehab / CAM 0.47 [0.43, 0.51]" | signed, with the registered-MSD deviation |
| 7 | "MechLearner reports 11-77 version switches … even on stationary mechanisms" | signed for dev families 0-2 only |
| 8 | "operator now also seals process-global python / numpy RNGs and module train/eval flags" | signed; "ALL learned state" NOT signed |

## Not done / could not test
- No arm that learns the goal semantics from outcomes (Q-RCV-1); no minimal two-version routed ridge (Q-RCV-2).
- cam_live, rehab, rehab_off not rerun on fresh seeds (claim 2's cam_live numbers are re-derived, not re-run); C2 not
  rerun (REHAB-C's lanes own its queue); silent_rare / labworld not tested; U-space C2 statistics not re-derived.
- REHAB-C's 61 REX traces were not re-read; 3 own cells instead. REHAB-C cells finishing after 05:51Z are not in the
  re-derivation snapshot.

Files: this index; `REHAB-C-VERIFY_{MECH,STAGEF,LEAKS,REXPERSIST,C2DRIFT,C0,OPERATOR}.md`;
`REHAB-C-VERIFY_KB_ENTRIES.md`; `REHAB-C-VERIFY_PROGRESS.md`; code + logs `code/REHAB-C-VERIFY/`;
`results/cam_rehab/VERIFY-C/`; `experiments/CAM-REHAB-VC{,1,2,3}/`.

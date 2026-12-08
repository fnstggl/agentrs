# CAM-REHAB-B6 (REHAB-B)

| field | value |
|---|---|
| version | 1 |
| status | registered |
| registered | 2026-12-08 |
| team | REHAB-B |
| git_commit | 7d73254d8335715682029351ca22979a8f9053e1 (+ uncommitted REHAB-B files) |
| resources | CPU 103 only, 1 process, 1 BLAS / torch thread (coordinator lane, 2026-12-08 ~21:50 UTC) |
| budget | < 15 CPU-min |
| dependencies | python 3.12, torch 2.14.1+cpu, numpy 2.5.4, scipy 1.18.1 (/workspace/venvs/clr); CAM Live modules imported read-only from the research worktree cam_live/src (byte-identical to c8db8c48a: git diff c8db8c48a -- cam_live/src is empty) |

## Question

Does REHAB-A's research copy (cam_rehab/common/camrehab, INTERFACE v1: 'every parameter write goes through CamLearner.apply_step') write learned state outside its learner's entry points, and can REHAB-B's operator govern it without changing its behaviour?

## Hypothesis

[HYP] (a) the census finds writes of learned state outside the learner's entry points (agent-side anchor additions in end_episode, LCL betting-test state updates that set decision authority, agent / store RNG); (b) governed at agent-event granularity: 0 bypass detections and a final state bitwise equal to the ungoverned run.

## Refutation criterion

(a) is refuted if the census finds no write outside the learner's entry points; (b) by any bypass detection in governed mode or any state digest difference to the raw run.

## Architecture

REHAB-A's research copy (camrehab.model.CamResearchModel + camrehab.learner.CamLearner + camrehab.agents.CamAgent 'cam_live'), imported read-only from cam_rehab/common (not modified)

## Environment

REHAB-A's goal-reaching environment and evaluator (camrehab.envs, EnvConfig() defaults), in-process handle (the census needs the agent object in this process)

## Configuration

```json
{
 "seeds": [
  0,
  1
 ],
 "agent": "camrehab cam_live",
 "runs": 2,
 "episodes_per_run": 10,
 "evaluator": "camrehab.envs.Evaluator(EnvConfig(), n_families=2, sealed_seed=12345+seed), in-process handle"
}
```

## Commands

- train: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src taskset -c 103 /workspace/venvs/clr/bin/python cam_rehab/B/scripts/exp_b6_a_census.py --seeds 0 1`
- evaluate / analyse: `(in the same script)`

## Expected outputs

results/cam_rehab/B/CAM-REHAB-B6/seed<k>/{metrics,env,DONE}.json

## Seeds

development seeds (no sealed seeds: this workstream's controlled world is not an evalx benchmark yet); per-seed values + 95% t-intervals across seeds

## Deviations from protocol

- PROTOCOL §2 process separation: except CAM-REHAB-B5, learner and world run in one process; the learner code path never receives the world object (structural separation only).
- Seeds are development seeds; no sealed evaluation seeds. Results are [EMP-ours] at development level and need an independent rerun before they count as findings.

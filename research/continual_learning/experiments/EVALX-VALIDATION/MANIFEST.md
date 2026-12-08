# EVALX-VALIDATION (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `d09d72c9e038c5df25c9ef1b5bf9cf6fec173ce780501376e9cfdbf3a14bbc93`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** Does the independent separate-process evaluator (clr.evalx) reproduce the in-process clr.core.run_stream measurements of existing learners where both measure the same thing, while adding process isolation, randomised mixed-context and single-sample queries, canaries, purity, kill-and-restart persistence, fresh-learner references and section-11 A-H metrics?

**Hypothesis.** H1: training is identical (same public events, same order, single-thread deterministic), so the sealed R[t,i] equals run_stream's R bitwise for the float64 analytic learner; for the float32 MLP learners R agrees except where mixed-batch BLAS blocking flips an argmax / perturbs R2 by < 1e-5. H2: kill-and-restart outputs are bitwise identical for all three learners. H3: forgetting / BWT / final accuracy from clr.evalx.metrics equal clr.metrics.summarize up to the documented definitional difference (curve end before end_task vs evaluation row). H4: no leak / purity / canary / persistence flag fires for these honest learners; the compositional task descriptor inside x is reported as privileged context.

**Refutation criterion.** Any analytic R cell differing from run_stream by > 1e-12; any MLP R cell differing by > 1e-3 (beyond float32 batch effects, i.e. training divergence); any restart output not bitwise identical; any canary / eval_impurity / persistence_mismatch / train_eval_overlap flag on an honest learner; any cell without DONE.json reported as complete.

**Git commit at registration.** `45a31158522b41b1b7eae83ed90c6032b144abbd`

**Architecture configuration.**
```json
{
 "learner_seed": "= cell seed (dev) / sealed index (sealed)",
 "learners": {
  "analytic-rf1024": {
   "cls": {
    "key": "analytic",
    "kind": "relu",
    "lam": 1.0,
    "width": 1024
   },
   "comp": {
    "key": "analytic",
    "kind": "relu",
    "lam": 1.0,
    "width": 1024
   }
  },
  "finetune-adam": {
   "cls": {
    "activation": "relu",
    "hidden": [
     128,
     128
    ],
    "key": "finetune",
    "lr": 0.003,
    "optimizer": "adam"
   },
   "comp": {
    "activation": "relu",
    "hidden": [
     128,
     128
    ],
    "key": "finetune",
    "lr": 0.003,
    "optimizer": "adam"
   }
  },
  "replay": {
   "cls": {
    "activation": "relu",
    "budget": 200,
    "hidden": [
     128,
     128
    ],
    "key": "replay",
    "lr": 0.003,
    "optimizer": "adam"
   },
   "comp": {
    "activation": "relu",
    "budget": 500,
    "hidden": [
     128,
     128
    ],
    "key": "replay",
    "lr": 0.003,
    "optimizer": "adam"
   }
  }
 },
 "notes": "configs and hyper-parameters identical to results/baselines_sanity (session 1, hp_choice.json lr=0.003)"
}
```

**Environment configuration.**
```json
{
 "comp_heldout": "split_heldout: 50 trained capabilities + 20 never-trained novel combinations",
 "eval": {
  "canaries_per_row": 16,
  "curve_points": 8,
  "eval_batch": 64,
  "fresh_reference": true,
  "persistence": [
   "mid",
   "final"
  ],
  "recovery_budget_events": 4,
  "setting": "boundaries",
  "single_per_cap": 8
 },
 "order_seed": "batch order rng = stream seed (identical to RunConfig(seed=s))",
 "setting": "boundaries (task-agnostic test, end_task at hidden boundaries)",
 "streams": {
  "cls": {
   "factory": "clr.evalx.episodes:stream_episode",
   "kwargs": {
    "batch_size": 16,
    "epochs": 5,
    "family": "gaussian_class_incremental",
    "stream_kwargs": {
     "n_tasks": 20
    }
   }
  },
  "comp": {
   "factory": "clr.evalx.episodes:stream_episode",
   "kwargs": {
    "batch_size": 16,
    "epochs": 5,
    "family": "compositional_nonlinear",
    "stream_kwargs": {
     "n_tasks": 50
    }
   }
  }
 }
}
```

**Seeds.**
```json
{
 "dev": [
  0,
  1,
  2
 ],
 "sealed": 1
}
```

**Resource budget.**
```json
{
 "concurrent_processes": "evaluator + learner child, alternating",
 "cpus": "55 only",
 "memory_gb": 2,
 "threads": 1,
 "wall_estimate_min": 40
}
```

**Dependencies.**
```json
{
 "blas": "scipy-openblas-0.3.34",
 "numpy": "2.5.4",
 "python": "3.12.16",
 "scipy": "1.18.1",
 "torch": "2.14.1+cpu"
}
```

**Training command.** `cd research/continual_learning && PYTHONPATH=src CLR_SEALED_DIR=<dir outside the repository> taskset -c 55 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 /workspace/venvs/clr/bin/python -m clr.evalx.runner run experiments/EVALX-VALIDATION/manifest.json`

**Evaluation command.** `cd research/continual_learning && PYTHONPATH=src taskset -c 55 env OMP_NUM_THREADS=1 /workspace/venvs/clr/bin/python experiments/EVALX-VALIDATION/compare.py`

**Expected outputs.**
- results/EVALX-VALIDATION/<config>__s{0,1,2}/ and <config>__sealed0/ (R.npz, items.npz, metrics.json, checks.json, curves.json, resources.json, env.json, cell.json, DONE.json)
- results/EVALX-VALIDATION/SUMMARY.json, SUMMARY.md
- results/EVALX-VALIDATION/comparison.json, COMPARISON.md (evalx vs in-process run_stream vs session-1 stored runs)

**Status at registration.** registered

**Deviations.** none at registration

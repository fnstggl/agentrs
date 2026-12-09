"""Continual superlearning evaluation (WS-CL, Gate 5; docs/CONTINUAL_PROTOCOL.md). EVALUATOR / HARNESS SIDE.

    from crucible6.continual import spec, estimators, capability, transfer, runner, analysis
    specs = spec.make_streams("c6-cl-x", ["A-intake", "A-ignition", "A-mixing"], n_replicates=2, budget=100_000)
    runner.StreamRunner(specs[0], condition="continual", learner="ppo", seed=0, root=ROOT).run()
    analysis.analyse(ROOT, "c6-cl-x")            # acquisition costs, transfer, retention, Observatory records

Modules:
* spec: capabilities (Family A types, Family C rungs), Williams-design phase orders, stream specifications and their
  world blocks (gen.disc development seeds under this workstream's own tag);
* estimators: CRIT-B, acquisition intervals, Kaplan-Meier, restricted means, the floored forward-transfer ratio and its
  lifetime / compute variants, the crossed two-way cluster bootstrap, retention states and change classes (pure numpy);
* capability: evaluation world sets, chance controls, the per-checkpoint capability evaluator (frozen checkpoints,
  fresh learner per evaluation, knowledge state checked);
* transfer: the phase-boundary operators of each condition (continual, fresh, weight_only, permuted, replay_flush);
* runner: one stream unit (condition x learner seed x replicate) through the v5 harness, resumable;
* analysis: reads the phase records, computes every estimate and writes the stream and summary run records the
  Observatory renders (G03 / G04 / G06 / G07).

Nothing in this package is imported by crucible6.learn, crucible6.learners or crucible6.env, and no learner ever
receives a capability id, family name, phase label, criterion or evaluation outcome.
"""

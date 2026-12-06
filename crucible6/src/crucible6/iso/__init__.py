"""Isolation of untrusted learners (workstream O; ISOLATION_DESIGN.md adopted as D6-13; acceptance E11).

    launcher.Cluster          starts the jailed roles: evaluator (sealed seeds, third uid), simulator (VecEnv behind
                              C6F1 frames), learners (client package + own code only); the launcher is the orchestrator
    host                      the simulator role (L-channels to learners, E-channel to the evaluator, control pipe)
    evaluator                 the evaluator role (salt in a 0700 directory it owns; sealed pools as arrays + aliases)
    fs                        read sets: client tree, site-packages allow-list view, exposure guard; per-instance uids;
                              the learner chroot tree (C6-ISO-1)
    quota                     the per-learner disk budget watchdog (C6-ISO-2)
    jail                      the Landlock/seccomp/uid jail (carried over from Crucible 5)
    attacks                   E11 attack probes (copied into a learner's code directory as ``c6attack``)
    bundle, track_a_driver    the Track A equivalence demo (E11.C12)
    e11                       ``python -m crucible6.iso.e11 run|check``: raw evidence and criteria (E11/v1)

The client package a learner imports is `crucible6_client` (crucible6/src/crucible6_client).
"""

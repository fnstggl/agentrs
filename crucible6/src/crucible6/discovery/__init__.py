"""Discovery engine D0-D5 (Crucible 6 discovery programme, WS-DX; DISCOVERY_DIRECTIVE Part III sections 7-10, 12,
20; protocol in docs/DISCOVERY_PROTOCOL.md). EVERYTHING HERE IS EVALUATOR-SIDE.

    levels              the operational D0-D5 definitions (evidence, controls, evaluator, margins)
    worlds              evaluator-controlled world sets: fresh development sets, nuisance variants, observation-
                        equivalent twins, knockouts (read hidden params; never a learner input)
    rollout             evaluator episode engine on frozen policies (no update path) with exact event provenance
    trajectory          the evaluator-side trajectory record format the untargeted detector reads
    mechanism_fingerprint  canonical mechanism fingerprints (mechanism identity and causal structure, never location
                        or appearance)
    novelty             deduplication of candidates against registered discoveries
    candidate_detector  untargeted detector over trajectory records -> CANDIDATE registry only
    registry            two append-only JSONL stores (candidates, verified), directive Part III section 10 schema
    verifier            the independent verification protocol (Part III section 9) on fresh worlds and frozen
                        checkpoints; D1/D2 through evalx.l2; D3 behavioural; D4 composition; D5 generative
    reference_policies  calibration-only reference policies (privileged, memorising, leaking; never discoveries)
    verifier_calibration  the calibration suite (known positives, known negatives, adversarial cases) and its error
                        rates
    dependency_graph    verified dependency edges (intervention / ablation / artifact removal / matched comparison
                        only, never chronology) and the section 20 metrics

Isolation (WORKSTREAMS_D section 0; directive Part III sections 3 and 9): nothing in this package is imported by a
learner (crucible6.learn, crucible6.learners) and nothing it computes is passed to a learner's inputs, reward or
memory. The verifier loads frozen checkpoints read-only, never calls an update, and writes only to evaluator-private
directories; in strict-discovery experiments its outcomes are never returned to the learner (tests:
tests/test_discovery_isolation.py).
"""
SCHEMA_VERSION = "crucible6/discovery/v1"

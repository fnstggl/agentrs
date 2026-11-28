# Change requests of CB (competent baseline and decision loop)

## CB-1 — configs/cam_live.yaml: run the CB decision loop by default (owner of configs/; master's decision)

What: add an `agent` section to `configs/cam_live.yaml` (the configuration every live / staging run and every
substantive evaluation loads):

```diff
+# CB (operator redirection 2026-11-28b section 2): the backbone's own preference over the candidate set is the prior
+# policy; CAM's learned score corrects it only with verified evidence (predict.policy rule backbone_prior); the
+# agent's executed actions with their results are a data section of the proposer prompt (OWN RECORDS)
+agent:
+  selection_rule: backbone_prior
+  proposer_memory_chars: 2400
```

Why: docs/CB.md sections 1 and 4 — under `thompson_policy` 97-102 of 120 live choices and 21 of 32 measured B
choices were schema-walker settings (backbone candidates got 0.19-0.46 of the probability); under `backbone_prior`
30 of 41 choices were the backbone's, SW:rle was solved in 1 decision (B: 3, A: not in 10), MECH became a coherent
measurement sequence, and the planning task ran without operator requests. `agent.operator_requests = "passive"` is
already the AgentSettings default (agent.py, CB). The AgentSettings default `selection_rule` stays `thompson_policy`
so that the existing unit / integration tests (debug configurations with their own `agent` sections) keep their
semantics; this change affects only runs that load the configuration file. Checkpoints are unaffected (the rule is a
setting; the calibration state of the new rule initialises fresh and is reported as
`prior_calibration_fresh_on_load`).

Test: `tests/integration/test_cb_loop.py` (rule in the real agent path), `tests/predict/test_cb_prior.py`.

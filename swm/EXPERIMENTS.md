# Experiment manifest

Every run is listed here, including failed and aborted ones. Status: smoke | pilot | controlled | failed | aborted.
Results live in `results/<run_id>/` (manifest.json, metrics.json, trajectories.jsonl, swm snapshots).

| run_id | date | benchmark | condition | models (learn → exec) | tasks (learn/test) | seeds | cost $ | status | headline |
|---|---|---|---|---|---|---|---|---|---|
| smoke-llm-client | 2026-12-09 | — | client connectivity | ds-flash, glm-flash | — | — | <0.001 | smoke | both providers answer; DeepSeek thinking can be disabled |
| smoke-toy | 2026-12-09 | toy order desk (scripts/smoke_toy.py; pipeline check only, not a result) | full SWM | ds-flash → ds-flash | 6 / 0 | 1 | 0.013 | smoke | loop runs end to end; found and fixed a bug (skill `call()` clashed with tool argument `action`); learner wrote a rule about its own broken skill → prompt now forbids rules about skills |

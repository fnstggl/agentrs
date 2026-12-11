# P3 Team B (knowledge-to-action integration) progress

Started 2026-12-11. Brief: archaeology/P3_BRIEF.md. $0 so far. No commits.

## Owned paths
- src/swm2/runtime/utilization/ (new), experiments/p3/utilization/ (new), tests/swm2/runtime/test_utilization*.py (new)
- additive flag/plugin registration in src/swm2/core/system.py only
- archaeology/raw/P3_B/, archaeology/P3_B.md

## Milestones
- [ ] M1 read code path knowledge -> executor
- [ ] M2 diagnose retrieved-but-unused cases (taskabl traces, round2 A probes, NEO pilot test)
- [ ] M3 mechanisms (a)-(e) as plugins + flags + tests
- [ ] M4 utilisation metric instrumentation
- [ ] M5 offline replay eval
- [ ] M6 paired live design + cost estimate -> SendMessage main; wait for approval
- [ ] M7 hand-back archaeology/P3_B.md

## Scratch
- archaeology/raw/P3_B/out/ (gitignore line needed: coordinator to add `archaeology/raw/P3_B/out/`)
- taskabl traces extracted to archaeology/raw/P3_B/out/taskabl/traces/{fresh,learned}

# SYN-MECH progress (Round 3, session 2)

CPU: 53 (1 thread). Write scope: reviews/R3/SYN-MECH/ only.

## Done (final)
- Read everything the brief requires (see DESIGN.md header and Appendix B); fetched + verified arXiv 1806.02261,
  1412.3730, 2210.01948.
- DESIGN.md: §0 thesis / changes vs X3 (C1-C8); §1 architecture (state, operator, inference, protection table, §15
  six-step mapping); §2 guarantees G1-G9 with scope codes + Round-2 counterexample ledger; §3 memory/compute; §4 routing;
  §5 pre-registered predictions (E-B4, E-B5 per level, E-B6, E-B9, E-B10 L1-L5 offline + interactive, E-B1/2/3/7/8/11/12,
  scaling, indistinguishable, CD-SUITE) written BEFORE the check; §5.9 CD-SUITE results; §5.10 amendments A1-A4;
  §6 implementation plan; §7 CAM integration (Stage C0-C3, Part 6 item 10); §8 kill criteria; App. A proofs; App. B refs.
- checks/cd_suite.py run (60 runs, ~7 CPU-min, CPU 53): stream identity with R2-CAUSAL verified bitwise;
  P-CD-1..4 supported on held-out seeds, P-CD-5 refuted (delay 6-8 steps; duplicates without merges),
  P-CD-6 partially refuted (dev seed only).
- KB_ENTRIES.md: C-SYNMECH-1..6, Q-SYNMECH-1..5, D-SYNMECH-1..3.

## Running
- nothing (no background process of mine is alive)

## Next (for Phase 5 / Round 4, not this team)
- Round 4 adversarial review of DESIGN.md by non-authors; Phase-5 implementation per §6 starting with CD-SUITE + A1-A2.

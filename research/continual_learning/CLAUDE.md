# CLR research lab — standing instructions for every session working here

**Mission (operator, DIRECTIVE.md Part 7, 2026-12-10):** discover a neural architecture whose intelligence
compounds. It should learn increasingly expressive nonlinear representations, grow its computation when needed,
compose acquired capabilities, keep them without irreversible destructive forgetting, and demonstrably beat frozen
models with the strongest memory systems. Parameter count is not a hard constraint. This replaces the earlier
narrower focus. Rounds 1-7 are background (REPORT.md), not the agenda.

**Start here:**
1. Run the `continual-intelligence-research` skill (`.claude/skills/continual-intelligence-research/SKILL.md`).
2. Read `dni/FRONTIER.md` → `dni/TEAMS.md` → `dni/HYPOTHESES.md` → `NEXT_SESSION.md`.

**Coordinator duties:**
- Ask the Part 7 §20 questions at every session start and before every expensive run (`dni/REVIEWS.md`).
- Default to discovery mode: small decisive experiments, durable records (`dni/lab/record.py`), keep / discard
  decisions, failed ideas kept (`dni/FAILED_IDEAS.md`).
- Confirmation mode (sealed, frozen predictions) only for large signals on the relevant tier.
- Do not drift into benchmark engineering, literature counting or confirming marginal effects.

**Never:**
- Use CPUs outside 48-55 / 96-103, or any GPU, without explicit operator authorisation.
- Kill processes by pattern.
- Touch live CAM, Crucible 6, other worktrees or shared environments.
- Write credentials, emails, tokens or the sealed-salt location into this public repository.
- Deploy anything to CAM Live, or bypass its gates.

Only the coordinator commits and pushes.

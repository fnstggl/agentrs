---
name: continual-intelligence-research
description: Run or resume the CLR lab's Developmental Neural Intelligence (DNI) research programme — coordinator procedures for strategic review, hypothesis registry, rapid discovery loops with durable records, promotion to confirmation mode, team briefs and independent criticism. Use when working on research/continual_learning, starting or resuming a research session, launching research teams, deciding which experiment to run next, or recording / reviewing experimental results.
---

# Continual-intelligence research (DNI) — coordinator skill

Mission and rules: `dni/CHARTER.md`. Operator directive: `DIRECTIVE.md` Part 7 (verbatim). This skill is the
procedure. Version 1 (2026-12-10). Detailed protocols — hypothesis cards, run discipline, evidence rules, who may judge
what, the critic protocol, idea generation, drift checks, ask-vs-act, session records and the never-adopt list — are
in `PROTOCOLS.md` next to this file (adapted from a read-only review of four research-skill repositories,
`dni/teams/KS/SKILLS_REVIEW.md`; none is installed).

## 1. Session start (every session, before anything else)

1. `git fetch` and recover newer work on `research/cam-continual-learning`. Commit any team output left uncommitted
   (agents never commit).
2. Read, in order: `dni/FRONTIER.md` → `dni/TEAMS.md` → `python dni/lab/record.py tail 30` → `dni/HYPOTHESES.md` →
   `NEXT_SESSION.md`.
3. Check which team processes are running: only through PIDs recorded in team `PROGRESS.md` files. Never use
   pgrep / pkill patterns.
4. **Strategic review.** Answer the DIRECTIVE Part 7 §20 questions in `dni/REVIEWS.md` (dated, five to ten lines):
   - Fundamental question or marginal polish?
   - Does the next experiment distinguish hypotheses?
   - Right benchmark for the capability?
   - Fixed capacity assumed?
   - New mechanism or comparison of known ones?
   - Are features learned?
   - Beyond memory?
   - Does the evidence justify more?
   - What would a leading independent ML researcher criticise?

## 2. The discovery loop (default mode)

For each idea:
1. **Hypothesis card.** Register a row in `dni/HYPOTHESES.md` with:
   - id, RQ, falsifiable statement;
   - decisive test with blind outcome branches and the action for each;
   - killer baseline;
   - budget agreed before the first run;
   - graveyard scan of `FAILED_IDEAS.md` (PROTOCOLS §A).
2. **One change.** Keep it small and reproducible (code in the team folder).
3. **Bounded run.** ≤ 30 CPU-minutes by default, dev / validation data only (`dni/lab/streams.py`, `dni/lab/data.py`,
   dev seeds).
4. **Score.** Use `dni/lab/scorecard.py`. Never one scalar: retention, learning, intelligence and architecture are
   all reported.
5. **Record.** `dni/lab/record.py: record(..., decision=keep|discard|iterate|crash|promote, reason=...)`.
   - Every reported number must be recomputable from LOG / raw files by a script in the team folder
     (PROTOCOLS §C).
   - The executor never acquits its own merit claims; a fresh critic does (PROTOCOLS §D-E).
6. **Remember failures.** A discard also gets a `FAILED_IDEAS.md` line saying what it taught.
7. **Keep going.** Iterate until the signal is large or clearly absent. Do not sweep blindly: each run must be able
   to change a decision.

Always include the strong simple baseline for the question: fine-tune, replay at equal memory, a fresh learner,
joint (reference), retrieval / kNN given the same experience, and an equally large conventional model when capacity
grows.

## 3. Promotion to confirmation mode

Promote only when all hold:
- the discovery effect is large (≥ 0.02 on the primary metric and not explained by memory, information or
  capacity differences);
- it is on the tier most relevant to the claim;
- an independent critic (team K or a fresh subagent) found no fatal flaw.

Then:
1. freeze the hypothesis, the code sha and the criteria;
2. register evalx manifests;
3. freeze predictions before any sealed run;
4. run sealed seeds with an evaluator that did not build the candidate;
5. report from raw files.

Never confirm marginal effects on toy benchmarks (the R6-R7 E-B4 lesson, `dni/FAILED_IDEAS.md` F-R-7). Never
tune on sealed or test data.

## 4. Running teams

- Every team brief starts with: "read `dni/AGENT_PREAMBLE.md` and obey it". Then give:
  - the question;
  - the team's CPU sub-lane (from `dni/TEAMS.md`, CLR lane 48-55, 96-103 only);
  - its folder;
  - the deliverables;
  - a bounded scope;
  - a ≤ 300-word final report.
- Teams must differ intellectually; do not hand every team a variant of one architecture. Radical teams (I*) work
  blind to earlier proposals until their first proposal exists.
- Allocate CPUs and agent time by expected scientific value. Kill nothing you did not start.
- When proposals land, send them to critics with file paths only. Give each critic a different role: kill-argument,
  prior-art, validity auditor, simplest-explanation (PROTOCOLS §E).
- Label every verdict "same-family critic": no external model provider is authorised, and none may be called
  with project files.
- At stage boundaries, a fresh agent reads the record (not a summary) and runs the drift check (PROTOCOLS §G).

## 5. Literature standard

Depth over breadth. Read the full methods, derivations, appendices and code of the few papers that bear on a
question, and answer the eleven questions of Part 7 §6 for each. Write syntheses that combine mechanisms, not lists.
Reproduce central mechanisms of important papers in simplified form. Never count papers.

## 6. Milestones and records

- After each meaningful landing:
  1. update `dni/FRONTIER.md` (the six points);
  2. update `dni/TEAMS.md`;
  3. merge proposed registry edits;
  4. commit (coordinator only; message ends with the attribution line the harness specifies);
  5. push.
- Large artefacts stay local (gitignored) with a regeneration note.
- Never write credentials, emails, tokens or the sealed-salt location into the repository (it is public).

## 7. Hard boundaries

- No live CAM or Crucible 6 resources (CPUs 0-47, 56-95, 104-111) and no GPUs unless the operator authorises them.
- One numerical thread per process.
- CAM work only on isolated research copies; never deploy; never bypass safety gates.
- Third-party skills or code: pin the commit, review the licence, network use and instructions, and never run
  installers.

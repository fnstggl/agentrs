# CLR recovery manifest (session 2, 2026-12-08 ~21:20–21:45 UTC)

Written by the session-2 coordinator after a read-only inventory, following DIRECTIVE Part 5 §2. Nothing was reset,
cleaned, stashed or overwritten during recovery.

## 1. Repository state found

| item | value |
|---|---|
| remote branch | `origin/research/cam-continual-learning` |
| remote HEAD (fetched 21:23 UTC) | `905b8d2d812c4622662706ddb77c8e4cdeec736e` (`CLR ARCH-X1: Additive Evidence Networks …`) |
| fork point | `c8db8c48a` (origin/feat/cam-live); 22 commits ahead (`git rev-list --count c8db8c48a..origin/…` = 22) |
| local worktree | `/workspace/agentrs-wt-clr`, branch `research/cam-continual-learning`, HEAD = remote HEAD, 0 ahead / 0 behind |
| staged / modified tracked files | none (`git diff`, `git diff --cached` empty) |
| sparse checkout | yes (91% of tracked files present: the CAM Live runtime trees are partly omitted; research tree complete) |
| stash entries owned by CLR | none |
| other CLR worktrees | none (only `/workspace/agentrs-wt-clr`) |
| CLR processes alive | none (`ps` shows no process of `/workspace/venvs/clr` or under the worktree) |
| test suite | `PYTHONPATH=src pytest tests` → **131 passed** (21:40 UTC, CPUs 104-111, 1 BLAS thread). Without `PYTHONPATH=src` the suite fails at import. |

## 2. Recovered (uncommitted) local work

| path | content | state |
|---|---|---|
| `proposals/H1/` (entire directory, 95 files) | ARCH-H1 HDAM: `PROPOSAL.md` (72 KB, complete 10-section draft written 12:33), 11 section drafts (`*_draft.md`, 12:22–13:10) holding updated numbers that were never folded back into PROPOSAL.md, `KB_ENTRIES.md`, `proto/` (hdam.py + 12 experiment scripts + analyze.py + persist_test.py + run_queue.sh), `results/` (32 JSON files + SUMMARY.md regenerated 13:00), `logs/` | **experiments complete, assembly incomplete** (see §4) |
| `reviews/R2/BRIEF.md` | Round 2 cross-examination brief written by the session-1 coordinator at 13:00 (assignments X1→{X2,H2}, X2→{X3,H1}, X3→{X1,H3}, H1→{X1,H2}, H2→{X3,H3}, H3→{X2,H1}, THEORY→all) | survived; **never launched** |
| `results/E-A1/rows_{0,1,2}.json`, `results/E-A1/log.txt` | per-seed full-precision rows of E-A1 (the committed `rows.jsonl` holds the same 84 rows with 3-significant-digit strings) and the run log | complete raw data, now committed |

The H1 agent's last transcript (session-1 task `a2c63d757ad27e0fe`, last write 13:13 UTC) shows it was editing the section
drafts (`header_draft.md`, `spec_draft.md`, `theory_draft.md`, `results_narrative_draft.md`) to carry the final E1/E4/E9
numbers into PROPOSAL.md, waiting for the last `exp_generalize.py comp routed` run, when the account hit its weekly usage
limit. That run finished at 13:02 (`results/E4_comp_routed.json`) and `logs/queue.log` ends with `QUEUE_DONE`.
The one segfault in `logs/queue.log` (dense D = 16,384 unblocked LAPACK on a ≥ 2^31-byte matrix) was fixed by the H1
team with a blocked Cholesky; `results/E1_storage_measured.json` (12:47) contains the D = 16,384 row.

## 3. Missing work

- No team's committed work is missing: every Round-1 team except H1 has a commit (table §5), and every team except H1
  has its KB lines in `kb/claims.md` (claims per team: AUD2 20, THEORY 16, ICLMATH 16, B 16, X3 15, LITC 15, X1 14,
  ICL 14, A 14, RETG 13, AUD1 13, X2 12, LITE 12, LITD 11, H3 11, IMPLW 10, IMPLN 9, H2 9).
- H1's KB lines (`proposals/H1/KB_ENTRIES.md`) are not merged into `kb/`.
- Agent hand-back messages of session 1 are not in the repository. Partial transcripts survive only in the session-1
  task directory under `/tmp/claude-0/…/tasks/` (ephemeral). They are not needed: every team wrote its report to disk.
- `STATUS.md` (session 1) listed ICL-IMPL, X1, X3, H1, H2, H3, IMPL-N and IMPL-W as "running"; all but H1 committed
  afterwards. Corrected in the new STATUS.md.
- E-A1b: **never started** (no manifest, script or result file; mentioned only in `kb/disagreements.md` D-COORD-1 and
  `results/E-A1/RESULTS.md`).
- Round 2: **never started** (only the brief exists; `reviews/R2/` has no review).

## 4. Experiments

**Completed and committed** (all [EMP-ours], single team, *not yet independently rerun* unless stated):
E-A1 (84/84 configs, 0 violations; coordinator-run); RET-G determinism + retention examples (coordinator rerun 20/20
tests); THEORY numerical checks (104) and ICL-MATH checks (102); ICL-IMPL E1–E8 (`results/icl/`); IMPL-N 22 baselines,
61 tests, 3-seed sanity comparison (`results/baselines_sanity/`); IMPL-W causal worlds + OA reproduction
(`results/worlds/`); X1, X2, X3, H2, H3 prototype experiments (`proposals/*/proto/results`, `proposals/H3/results`);
AUDIT-1 CAM baseline probe and parameter-change analyses (`audit/*.json`).

**Completed but uncommitted until this recovery:** H1 E0 exactness, E1 storage (formulas, span, measured), E2 capacity
(dense d64/d8, routed, arrowhead, WTA, approximate), E3 interference, E4/E5 generalisation (comp, cigauss, digits ×
hybrid/kernel/routed/sketch/mlp/tpr, 3 seeds + seed-99 tuning + routed λ sweep), E6 persistence, E8 WTA nnz, E9
structural retention (routed D = 65,536, 3 seeds).

**Partially completed:** H1 write-up (PROPOSAL.md lacks the final numbers that are in the section drafts; the H1.f
verdict row still reads "to be read from E4/E5" although E4 is complete). No experiment is partially run.

## 5. Actual status of every team (session 1)

| team | deliverable | commit | status |
|---|---|---|---|
| AUDIT-1 | audit/CAM_LIVE_AUDIT.md + scripts + JSON | e46d6b38f | done |
| AUDIT-2 | audit/OTHER_LEARNERS_AUDIT.md, audit/crucible_for_stage8.md | 1d994b2cd | done |
| LIT-A | lit/A_*, kb/papers_A.jsonl, kb/repos_A.jsonl | 812cd9919 | done |
| LIT-B | lit/B_*, kb/papers_B.jsonl, kb/repos_B.jsonl | b78c06912 | done |
| LIT-C | lit/C_*, kb/papers_C.jsonl, kb/repos_C.jsonl | 762b1dcff | done |
| LIT-D | lit/D_*, kb/papers_D.jsonl, kb/repos_D.jsonl | 20b96127a | done |
| LIT-E | lit/E_*, lit/ICL_citations.md, kb/papers_E.jsonl | 9af3b1ad1 | done |
| THEORY | theory/FORGETTING_THEORY.md | 88fd1f113 | done |
| ICL-MATH | theory/ICL/ | fe5113e92 | done |
| RET-G | theory/RETENTION_GUARANTEES.md, src/clr/verify.py | e75031933 | done |
| ICL-IMPL | src/clr/icl/, results/icl/ | eee3751b3 | done |
| IMPL-N | src/clr/neural*.py, results/baselines_sanity/ | 88b0c3097 | done |
| IMPL-W | src/clr/worlds.py, planning.py, results/worlds/ | 580d25bac | done |
| ARCH-X1 | proposals/X1/ | 905b8d2d8 | done |
| ARCH-X2 | proposals/X2/ | 3fcd2bf02 | done |
| ARCH-X3 | proposals/X3/ | 2d9815f6c | done |
| ARCH-H1 | proposals/H1/ | — | experiments done, write-up assembly unfinished → finished by H1-FIN (session 2) |
| ARCH-H2 | proposals/H2/ | cdae4502c | done |
| ARCH-H3 | proposals/H3/ | e787e46d9 | done |
| coordinator | framework, E-A1, STATUS, R2 brief | ffcc516d9, d9857b1e6, 8f97412fd, 13550b2a8 | R2 brief uncommitted until now |

No session-1 agent is alive. None will be resumed; missing pieces are reconstituted from saved files.

## 6. Resources found (21:23 UTC)

112 logical CPUs (56 physical × 2; CPU n and n+56 are hyperthread siblings). Live CAM: CPUs 0-23 (+ siblings 56-79), GPUs
0-1 — never used. Crucible 6: last commit 12:26 UTC, **no running process**; its documented lanes are inside 24-55/80-111.
Measured per-CPU utilisation over 3 s: < 12% on every CPU in 24-55 and 80-111 except transient single CPUs. Load
average 12. RAM 503 GB total, 294 GB available. Disk: 35 GB free on `/` (91% used) — more than the 13 GB of session 1.

Session-2 CLR lane (subject to re-measurement before every heavy batch; yield to Crucible 6 if it resumes):
**CPUs 44-55 and 96-111 (28 logical CPUs)** at launch; cut back at ~22:15 UTC to **48-55, 96-103** after Crucible 6's
recovery round (its WORKSTREAMS_R.md, D6-92) reserved exactly those for CLR. 1 BLAS/torch thread per process, each agent pinned to the
sub-lane listed in STATUS.md.

## 7. Remaining research questions (carried into session 2)

Open disagreements needing a decision: D-COORD-1 (float32 inverse-form RLS → E-A1b), D-RETG-1/D-THEORY-1 (tolerance vs
bitwise exactness of projections), D-THEORY-2 (forgetting reference under drift), D-X3-1 (joint-equivalence target vs
per-latent-cause target), D-X1-1 (no learned router vs routing), D-H3-1/D-H3-2/D-H2-2/D-LITE-1 (does dimension add
durable capacity), D-ICL-1/D-ICLMATH-2 (orthogonality loss in ICL basis updates), D-ICLMATH-3/D-A-1 (NP-hardness claim),
D-IMPLW-1 (online world model "immune to forgetting"), D-IMPLN-1 (CBP mean-activation transfer).
Central open questions: the protection/generalisation tension (H2, H3: exact probes, 13-35 pt worst-task loss); routing
without privileged context (X3, H3 rely on context codes / mechanism identity in parts); nonlinear feature growth with
exact backfill (X1, X2) at realistic scale; whether any mechanism learns reusable abstractions rather than memorising.

## 8. Continuation plan (executed in this order)

1. Commit and push this recovery (H1 raw state as found, R2 brief, E-A1 per-seed rows, DIRECTIVE Parts 5-6, RECOVERY.md,
   STATUS.md).
2. Wave 1 (parallel): H1-FIN (assemble PROPOSAL.md from drafts, no new science); Round 2 — six lens reviewers
   (each proposal reviewed by two) + THEORY-R2 (mathematical claims of all six, routing impossibility); E-A1b; REPRO-1 /
   REPRO-2 (independent reproduction of the strongest Round-1 claims); LIT-MATRIX + LIT-SYNTH; EVAL-HARDEN (independent
   evaluator, registry, resumable runner, §11 metrics, negative controls) + BENCH (E-B1…E-B12 generators, pre-registration);
   CAM-REHAB-A / CAM-REHAB-B (DIRECTIVE Part 6).
3. Integrate wave 1: merge KB lines, record disagreements, commit and push after each team lands.
4. Wave 2: Round 3 synthesis (several competing designs, VCEN one of them), Round 4 adversarial review by non-authors,
   V0–V3 prototypes + simple alternatives on the hardened evaluator, Observatory.
5. NEXT_SESSION.md kept current after every integration commit.

## 9. Addendum (~22:15 UTC)

- Two session-1 shells (X2 team, started ~11:00 UTC, children of the still-running session-1 CLI process) are sleeping
  in `until ! pgrep -f "exp_c.py" …; do sleep …` loops. `pgrep -f` matches the shell's own command line, so they never
  exit; they use no CPU and write nothing until they exit. Left untouched (they belong to another session's process).
- Lane cut-back to 48-55/96-103 (see §6).

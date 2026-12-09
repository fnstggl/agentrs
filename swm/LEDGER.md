# Research ledger (append-only, dated)

## 2026-12-09
- Started track. Branch: `claude/laughing-fermat-i2q85b` (the session's designated branch; all work
  confined to `swm/` so CAM and Crucible are untouched).
- Read research-depth skill (vtrivedy/skills @ 0bfbf8cbc5f4f3d91c00c9a6d037879c20c8265b, 34 lines): benign
  methodology advice, no executable content. Adopted: one idea, depth before breadth, let negative results falsify.
- Compute: no GPU locally; 4 CPU cores; DeepSeek ($28.95), OpenRouter (~$8.29), Vast.ai ($11.63) credentials
  configured. Caps in BUDGET.md.
- 02:40 UTC — Team G critique landed (`archaeology/G_critique.md`). Adopted its controls R1–R18 and **pre-registered
  falsification criteria F1–F12 (§7 of that file) as of 2026-12-09, before any controlled run.** Decision rule: the SWM
  idea is "supported" in our setting only if F1–F5 all pass; "cost-only / distillation" if F1 passes only on cost and F2
  fails. Main corrections to our reading of the blog (Verified from the figure data embedded in the page):
  (a) Fig. 1 compares each model's own notes vs one shared SWM built most likely by Opus 5.5; at a fixed builder (Fig. 5
  data) the SWM gain for DeepSeek is ~+20 points and 4.7x cheaper, not +47 and 90x;
  (b) the $0.14/task excludes the $312 learning run;
  (c) the "notes learning cost rises" curve is one May→June step coinciding with feedback becoming monthly;
  (d) the exam's "without SWM" arm is closed-book.
  Consequences for our design: builder×executor matrix (R1), strongest-notes baseline incl. consolidation and
  notes+scripts (R4), full cost ledger with amortised learning (R7), sealed split with seen / recombined / unseen
  mechanisms (R9), retention tests (R10), ≥3 learning runs where affordable (R11), no SFT/RL claim (R16).

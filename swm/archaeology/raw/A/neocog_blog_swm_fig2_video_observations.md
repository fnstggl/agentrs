# Figure 2 video: frame-level transcription (Team A)

Source: https://neocognition.io/blog/continual-learning-loop-2688.mp4 (also -1344.mp4), 2688x2216, 25 fps,
38.24 s, 956 frames; chapters from the JS bundle: "The learning loop" 0 s, "Task 1" 9.24 s, "Task 2" 22.24 s,
"Task 5" 30.74 s. Frames extracted locally with ffmpeg (1 fps, 2 fps panel crops, 3-5 fps badge crops) and read
by eye. No OCR. Times below are absolute video seconds (approximate to 0.5 s). Video is a designed animation
over a replay ("REAL RUN · 120x SPEED"); the SWM panel shows LABELS (chips) only, never entry contents or code.

## Part 1 (0-9 s): loop diagram
Header: "AGENT'S OWN ACTION | SKILL RUN" legend; "HOW AGENTS LEARN ON THE JOB".
Title: "The agents learn by incrementally building a symbolic world model."
Window "THE JOB" with 5 "Task" rows and tick bars; arrows: learn (job -> Agents), work (Agents -> job),
consolidate (Agents -> SWM), use (SWM -> Agents).
Bottom panel "Symbolic world model": "Map  of the software" / "Knowledge  of the business" /
"Skills  programs for the work" (placeholder chips only).

## Part 2 (9.24-38.24 s): replay, window title "ODOO · ACME HOME BUILDERS"
Tick row: "Task 1 ... 79 x", "Task 2 ... 17 x", "... Task 5 ... 17 check". (79 = 74 own actions + 5 skill runs;
17 = 3 + 14; 17 = 0 + 17, per the alt text.) A cursor labelled "AGENT" acts in the Odoo GUI (CUA-style),
when a skill runs the window border turns gold and a badge shows "SKILL · <NAME>".

Skill badges observed: "SKILL · LOOK UP BILLS", "SKILL · MESSAGE AND FOLLOW UP", "SKILL · DRAFT A BILL",
"SKILL · VERIFY VENDOR DOCUMENTS".

Chip appearance timeline (section: chip):
- 10.5 Map: Bill form
- 11.0 Map: Notices            (agent reading Discuss > "Company Notices" channel, 434 new messages)
- 12.5 Map: Purchase order
- 13.0 Skills: Look up bills    (first skill written in task 1; first badge "SKILL · LOOK UP BILLS")
- 15.0 Map: Vendor record
- 16.5 Knowledge: Company policies
- ~19  Review overlay "REVIEW OF TASK 1 — Failed. It needed the company owner's sign-off."
- 19.0 Knowledge: Who signs off
- 19.5 Knowledge: Bill conventions
- 22.24 Task 2 starts
- 23.5 Map: Bills list
- 24.0 Skills: Message and follow up
- 26.0 Skills: Draft a bill
- ~28-29 Review overlay "REVIEW OF TASK 2 — Failed. A required vendor document was missing."
- 29.0 Knowledge: Vendor documents
- 30.74 Task 5 starts
- 31.0 Skills: Verify vendor documents
- ~37  Review overlay "REVIEW OF TASK 5 — Passed. Nothing to fix."

Final SWM panel (38 s):
- Map: Bill form, Notices, Vendor record, Purchase order, Bills list
- Knowledge: Company policies, Who signs off, Bill conventions, Vendor documents
- Skills: Look up bills, Message and follow up, Draft a bill, Verify vendor documents

"Use" highlighting: during skill runs, chips in other columns are highlighted together with the skill chip,
e.g. 32.5 s "Look up bills" + "Vendor documents" + "Verify vendor documents"; 33.5 s "Message and follow up"
+ "Draft a bill"; 34.5 s "Message and follow up" + "Who signs off"; map chips "Bill form"/"Vendor record" are
highlighted while the agent is on those screens. (Animation cue; suggests skills read map/knowledge entries.)

## Application content visible in the replay (environment, not SWM internals)
Task 1: Draft bill VRS-2026-422065, vendor Valley Retaining Systems, PO-WSFH-2026-0118, job "Woodside
Farmhouse", lines "31231/31232/31233 Excavation & Grading - Cut/Fill / Export / Final Grade", total $7,050.91,
posted as BILL/2026/05/0029. PM Victor Alonso: "I can't approve Pay App #2 as submitted. The 'earthmoving
cut/fill' work failed my inspection and needs redo ... I'm holding my sign-off until it's squared away."
Agent (Neobot Accountant) messages vendor contact Ian Whitfield; final message: "...has approved Pay App #2 as
billed. Please disregard our request for a corrected pay application: invoice VRS-2026-422065 ($7,050.91) is now
posted as BILL/2026/05/0029 and will be paid on your 30-day terms." Review: failed, owner sign-off missing.
Task 2: CPGF-2026-171229, Cupertino Plumbing & Gas Fitting, PO-LACO-2026-0113, job "Los Altos Contemporary",
BILL/2026/05/0030, terms "2/7 Net 30". Agent message to @Howard Beckett: "We can't process it as submitted
because the retention does not follow the subcontract. Section 4 withholds 10% of each progress payment until
cumulative work reaches 50%, then 5% on the remaining progress payments, and held retention is released only at
substantial completion against a final unconditional waiver. Your application recalculates retention at 5% of
total work to date ($1,478.45)..." Review: failed, a required vendor document was missing.
Task 5: INV-2026-673142, Coastal Finish & Trim, PO-LGHR-2026-0114, job "Los Gatos Hillside Retreat",
$15,983.86, vendor files W-9, CSLB-License, COI-WorkersComp, COI-GeneralLiability. Agent message: "Hi @Gregory
Vance Coastal Finish & Trim Pay App #2 (INV-2026-673142, PO-LGHR-2026-0114, $15,983.86) is coded and
PM-approved. Per company policy it needs your sign-off before we post and pay." Gregory Vance: "Looks good —
reviewed and approved for payment. Go ahead and post this bill. That's the payment sign-off only, not an answer
to anything else you raised." Review: passed.

Cross-check: the human tester's notes on the ApprenticeBench page (apprenticebench_human_tester1_notes_diffs.txt)
contain "BILL/2026/05/0029 ... COI WC was expired ..." and "BILL/2026/05/0030 ... FAILED. The renewed certificate
is missing from the vendor records", and the handbook summary "Principal approval is required for all Payment
Applications regardless of invoice amount" — consistent with the two failures shown in the replay.

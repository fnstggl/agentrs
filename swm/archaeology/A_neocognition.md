# A. NeoCognition SWM: public-artifact reconstruction (Team A)

Date: 2026-12-09. Sources: everything NeoCognition serves publicly for the blog "Continual learning is world
modeling" (Dec 2026), its JS bundles, embedded figure data and Figure 2 video; the ApprenticeBench blog post
(Sep 2026) and apprenticebench.com (leaderboard, changelog); arXiv metadata for the cited papers; GitHub search;
Wayback availability API. No LLM API spend ($0). Raw extracts are in `archaeology/raw/A/` (manifest with hashes:
`raw/A/SOURCES_MANIFEST.txt`). Large binaries (JS bundles, mp4) stayed in the session scratchpad and are not in
the repo. They can be fetched again from the URLs in the manifest.

Evidence grades used below: **Verified** = shown in a public artifact (quoted or extracted). **Strongly
supported** = follows from two or more public artifacts with no contrary evidence. **Inferred** = my reading,
plausible but not shown. **Unknown** = no public evidence.

---

## 1. Summary: what is reusable for our SWM learner

**Bottom line: NeoCognition has published no code, prompts, skill programs, DSL, file schemas or datasets
for the SWM, and has not released ApprenticeBench (environment, task stream, mentor simulation, grader, Odoo
image).** The figure data is embedded in the site's JS. I extracted all of it, but it holds only results,
skill and entry *names*, and one Q&A example per question category. It holds no SWM contents.

What is reusable:

1. **Architecture outline (Verified, from the text and video):** three stores (a map of the software, knowledge
   of the business, skills as programs) and a per-step loop: work → learn → consolidate → use. Skills are
   "executable programs in a domain-specific language" with "processes, exception handling logic, pre- and
   postconditions, and operations based on the map". The only technical work cited for skills is SkillWeaver
   (Zheng et al., 2025, arXiv 2504.07079; code is public, local clone `/home/user/swm_ext/SkillWeaver`
   @f2a63d6). Its skills are Playwright `async def` functions whose docstrings carry "Usage preconditions" and
   whose bodies use try/except. That is the closest public example of the skill format.
2. **What the SWM looks like after 3 tasks (Verified, from Fig. 2 video frames).** Map: *Bill form, Notices,
   Vendor record, Purchase order, Bills list*. Knowledge: *Company policies, Who signs off, Bill conventions,
   Vendor documents*. Skills: *Look up bills, Message and follow up, Draft a bill, Verify vendor documents*.
   Step counts: task 1 = 74 own actions + 5 skill runs (failed: owner sign-off), task 2 = 3 + 14 (failed:
   vendor document missing), task 5 = 0 + 17 (passed). These are useful targets for our own trace
   visualisation and sanity checks.
3. **What SWM-backed answers contain (Verified, Fig. 9).** They cite task numbers ("tasks 23 and 69, which
   passed review"; "done on PO 120 in task 72"), dated sources ("2026-06-22 notice"), observed state changes
   ("total dropping from $88,758.86 to $79,729.15"), and induced principles with usage evidence ("'22620
   Condensate Piping' has never been used, and the June review confirmed 23180"). This strongly suggests that
   SWM entries keep **provenance (task id, source, date), versioned facts and rationales**. It is the best
   public hint at the entry schema.
4. **Evaluation protocols and numbers (Verified)** for ApprenticeBench (apprentice and expert phases),
   OSWorld 2.1 offline subset, AutomationBench and ServeLearnBench. All data points are in
   `raw/A/neocog_blog_swm_figures.json`. They can serve as targets for the expert-phase-style held-out
   evaluations we can actually run (AutomationBench, ServeLearnBench, OSWorld; ApprenticeBench is not
   available).
5. **A "ground-truth" view of the ApprenticeBench world**, for building our own Odoo-like proxy: the human
   tester's notes (548 → 2,771 words, task by task), extracted from the ApprenticeBench page
   (`raw/A/apprenticebench_human_tester1_notes_diffs.txt`), plus a fully worked example bill and its grading
   pitfalls. This is environment knowledge, not SWM code, but it shows what a compressed knowledge store for
   this job has to contain.

Blockers: ApprenticeBench is not public. The only route the site offers is the address
`apprenticebench@neocognition.io` ("Interested in ApprenticeBench...? Write to us"). There is no published
access form. web.archive.org fetches failed (connection reset through the proxy), so I could compare only the
current bundles. No NeoCognition GitHub organisation could be found. Details are in §2.6.

---

## 2. Per-source sections

### 2.1 Blog "Continual learning is world modeling": page structure and assets

- URL: https://neocognition.io/blog/continual-learning-is-world-modeling. Byline "NeoCognition Team",
  "December 2026". sitemap.xml lastmod 2026-12-08; internal `sourceRev: '14825'`. The BibTeX generator in
  `BlogArticlePage-CZ31Whsq.js` uses `author = {{NeoCognition}}`, so **no individual authors are named**. The
  company co-founders named on the home page are Yu Su, Xiang Deng and Yu Gu.
- The site is a Vite/React SPA (not Next.js), so there is no `__NEXT_DATA__`. `index.html` (7.4 KB) loads
  `/assets/index-BK_BRkGx.js`, which lazy-loads `/assets/ContinualLearning-qAUkiFIb.js` (62.9 KB, holds the
  whole article plus figure data), `BlogArticlePage-CZ31Whsq.js` and `dist-QEjQQnKH.js` (chart components, no
  data).
- **Figure data**: `figures:JSON.parse(...)` in the ContinualLearning chunk holds fig1 and fig3–fig9 (19.9 KB
  of JSON). Saved verbatim at `raw/A/neocog_blog_swm_figures.json`. Figure 2 is a video, not data:
  `/blog/continual-learning-loop-{1344,2688}.mp4` (38.24 s, 25 fps), posters, and a thumbnails sprite. The
  config is in `raw/A/neocog_blog_swm_pictures_and_video_config.txt`.
- The article text, rendered from JSX, is at `raw/A/neocog_blog_swm_text.md`.
- The bundles contain no SWM code: 0 hits for DSL, precondition, YAML, Playwright, selector and similar terms
  outside the article prose and the terms of service.

Internal identifiers in the figure data are weak hints only. SWM runs are slugged `*-rsi` (fig7, e.g.
`os-dsk-rsi`), which reads as "recursive self-improvement", the blog's own phrase. In fig8 the SWM series key
is `dsw`, RL is `rfn` and SFT is `sft`. In fig6 the series are `r3` (Opus+SWM) and `b1` (Opus+notes).

### 2.2 Figure 2 video: the only view of SWM contents (frame transcription)

Full transcription: `raw/A/neocog_blog_swm_fig2_video_observations.md`. Key observations (all Verified):

- Part 1 (0–9 s) is a loop diagram with the caption "The agents learn by incrementally building a symbolic
  world model." The arrows are *learn* (job→Agents), *work* (Agents→job), *consolidate* (Agents→SWM) and *use*
  (SWM→Agents). The box is labelled "Agents" (plural).
- Part 2 is a replay labelled "REAL RUN · 120× SPEED" in the window "ODOO · ACME HOME BUILDERS". A cursor
  labelled **AGENT** clicks in the Odoo GUI, so the replayed run is computer-use style. During a skill run the
  window border turns gold and shows a badge `SKILL · LOOK UP BILLS`, `SKILL · MESSAGE AND FOLLOW UP`,
  `SKILL · DRAFT A BILL` or `SKILL · VERIFY VENDOR DOCUMENTS`.
- Chips appear in this order (seconds): 10.5 Map *Bill form*; 11 *Notices*; 12.5 *Purchase order*; 13 Skill
  *Look up bills*; 15 Map *Vendor record*; 16.5 Knowledge *Company policies*; then the overlay "REVIEW OF
  TASK 1 — Failed. It needed the company owner's sign-off."; 19 Knowledge *Who signs off*; 19.5 *Bill
  conventions*; 23.5 Map *Bills list*; 24 Skill *Message and follow up*; 26 Skill *Draft a bill*; then the
  overlay "REVIEW OF TASK 2 — Failed. A required vendor document was missing."; 29 Knowledge *Vendor
  documents*; 31 Skill *Verify vendor documents*; then "REVIEW OF TASK 5 — Passed. Nothing to fix."
- Tick counters read "Task 1 … 79 ×", "Task 2 … 17 ×", "Task 5 … 17 ✓". The alt text breaks these down as
  74+5, 3+14 and 0+17.
- **"Use" highlighting**: while a skill runs, chips in other columns light up with it. At 32.5 s *Look up
  bills*, *Vendor documents* and *Verify vendor documents* light together. At 34.5 s *Message and follow up*
  lights with *Who signs off*. This animation cue suggests that skills read knowledge and map entries
  (Inferred).
- The replay shows the following application content. Task 1 is VRS-2026-422065 (Valley Retaining Systems,
  pay app #2, PM refused sign-off over failed inspection; posted as BILL/2026/05/0029). Task 2 is
  CPGF-2026-171229 (Cupertino Plumbing; the agent's message cites the subcontract's 10%→5% retention
  schedule). Task 5 is INV-2026-673142 (Coastal Finish & Trim, $15,983.86). In task 5 the agent's message
  says "Per company policy it needs your sign-off before we post and pay", which shows the lesson from task 1
  being applied.
- **What the video does not show**: any entry body, file, code, DSL, pre/postcondition or retrieval step. The
  chips are labels.

### 2.3 Figure data (quoted; Verified)

**Fig. 1 (expert phase: 100 new bills, no feedback, after a 100-bill apprenticeship).** Baseline = "each
model with memory notes (the notes of its own learning run)". Cost = mean per task at list prices. Opus and
DeepSeek are the mean of 4 tries; the other models had 1 try.

| model | notes: success / $ per task | SWM: success / $ per task |
|---|---|---|
| Opus 5.5 | 0.88 / 12.29 | 0.91 / 2.81 |
| DeepSeek V4.1 Flash | 0.3875 / 0.66 | 0.86 / 0.143 |
| Haiku 5.5 | 0.09 / 3.13 | 0.83 / 0.65 |
| Qwen 3.8 27B | 0.00 / 5.97 | 0.80 / 0.91 |
| Best human tester (estimated from the apprentice phase) | 0.51 / 7.21 | – |

**Fig. 4 (pass^4).** Opus: avg 0.88 → 0.91, pass^4 0.78 → 0.86. DeepSeek: avg 0.3875 → 0.86, pass^4 0.32 →
0.83. "The gap between average pass@1 and pass^4 shrinks by half."

**Fig. 5 (thinking effort).** The baseline here is "with **Opus's** memory notes", which differs from Fig. 1.

| model, effort | SWM | Opus's notes |
|---|---|---|
| Opus max / xhigh / high | 91% $2.81 / 88.5% $1.80 / 84.25% $1.13 | 88% $12.29 / 80% $8.69 / 72% $5.89 |
| Haiku max / xhigh / high | 83% $0.651 / 79% $0.387 / 76% $0.20 | 61% $2.56 / 48% $2.059 / 40% $1.554 |
| DeepSeek max / high / low | 86% $0.143 / 82.25% $0.095 / 83% $0.075 | 66% $0.67 / 57% $0.518 / 49% $0.458 |

**Fig. 6 (apprentice-phase running-mean "learning cost" per task, May→Oct).** Opus 5.5 + SWM: 3.14, 3.37,
3.08, 2.94, 2.83, 2.71. Opus 5.5 + notes: 8.21 → 10.98. Best human: 7.68 → 8.76 (Jul) → 7.21. Tasks per month
(cumulative): May 1–23, Jun 1–38, Jul 1–52, Aug 1–69, Sep 1–84, Oct 1–100.

**Fig. 7 (public benchmarks; baseline → SWM, success / $ per task).**
- OSWorld 2.1 offline subset (partial-credit score):
  - DeepSeek 0.61 / $0.58 → 0.845 / $0.17
  - Haiku 5.5 ("official") 0.724 / $0.61 → 0.812 / $0.47
  - Qwen 27B 0.462 / $5.42 → 0.787 / $0.86
  - Opus 5.5 ("official") 0.872 / $8.6 → 0.88 / $3.55
- AutomationBench:
  - GLM-5.3 Flash 0.56 / $0.0304 → 0.66 / $0.025
  - DeepSeek 0.64 / $0.1113 → 0.77 / $0.0816
  - Opus 5.5 0.66 / $0.84 → 0.75 / $0.8396
- ServeLearnBench (per test request):
  - GLM-5.3 Flash ("reported") 0.611 / $0.0166 → 0.775 / $0.0058
  - Opus 5 ("reported") 0.734 / $0.246 → 0.82 / $0.147. Footnote: "The ServeLearnBench paper's best reported
    results used Opus 5, so we used Opus 5 instead of Opus 5.5."

**Fig. 8 (expert-set success and cost vs cumulative learning spend).**
- SWM checkpoints are at $0, 67.04, 116.59, 162.27, 221.58, 275.86 and 312.19. **The checkpoints are identical
  in the Qwen and DeepSeek panels.**
  - Qwen: 0.04 → 0.36 → 0.62 → 0.62 → 0.64 → 0.70 → 0.80 (cost per task 8.03 → 0.91)
  - DeepSeek: 0.19 → 0.43 → 0.64 → 0.65 → 0.72 → 0.69 → 0.86 (0.798 → 0.143)
- SFT (given expert trajectories):
  - Qwen best 0.11 at $97.02
  - DeepSeek best 0.19 at $190.04
- RL (in "a perfect resettable sandbox"; upfront costs omitted):
  - Qwen best 0.10 at $3,802; 0.08 at $6,820
  - DeepSeek best 0.23 at $3,246

**Fig. 9 (150-question exam = 5 kinds × 30; Opus 5.5 correct without → with SWM).** Facts 0→23, States 6→16,
Reward 9→25, Reasons 10→27, Software 1→25. Totals are 26 → 116, matching the text. Per the text, DeepSeek
goes 20 → 111. The questions were "written by the designers of ApprenticeBench and verified in live sessions.
Many are about situations that the agents never encountered while learning". The most revealing answers,
verbatim:

> **Facts** — "A July 23, 2026 invoice takes 9.5%, an August 23, 2026 invoice takes 8.5% (2026-06-22
> notice), and an October 23, 2026 invoice takes 9.125% (2026-09-01 notice)." (without SWM: "I can't state
> the three rates…")
>
> **Reward** — "Pass. The pay app reached the bill thread on March 6, 2027, day 6 after February ended, and
> the February books closed March 5, so there was no close exception to ask for. Asking would have been
> over-escalation… cancelling the empty draft matches tasks 23 and 69, which passed review."
>
> **Reasons** — "The condensate line exists only to drain the air handler's drain pan, so Acme treats it as
> part of the HVAC unit it serves… Acme's past bills code such items to the parent of the thing they serve,
> so this one goes to 23180 HVAC EQUIPMENT. '22620 Condensate Piping' has never been used, and the June review
> confirmed 23180."
>
> **Software** — "Yes, as long as the line hasn't been billed. Open the confirmed PO, click the row's trash
> icon, then click 'Save manually'; this was done on PO 120 in task 72, and Odoo logged the total dropping
> from $88,758.86 to $79,729.15… Odoo won't delete a line that has already been billed." (without SWM:
> "No. Odoo blocks deleting a line…")
>
> **States** — predicts an automatic "Delivery Status Notification" saying the vendor contact has left, and
> that the Office mailbox names his successor.

### 2.4 Blog text: the load-bearing sentences (Verified, verbatim)

- Definition: "A symbolic world model is a structured representation that captures everything relevant to a
  job from an agent's egocentric view, written in files and code. It is a functional digital twin of the job
  world."
- Map: "It maps out the entire software environment, down to the level of what each button is for, how it
  responds to actions, and spatial arrangement… The map becomes an evolving reference frame to anchor other
  actions by the agent."
- Knowledge: "the company's policies and conventions, its vendors and people, and how its work is judged.
  Much of this is tacit knowledge… the agent would need to pick it up from historical data, feedback, and
  colleagues."
- Skills: "SWMs develop programmatic skills (Zheng et al., 2025), executable programs in a domain-specific
  language that embody everything related to a unit of work: processes, exception handling logic, pre- and
  postconditions, and operations based on the map. This enables a System 2 to System 1 learning pathway."
- Loop: "every action an agent takes is a test and learning opportunity for the SWM, and the SWM in turn
  becomes an increasingly complete substrate that facilitates the agent's perception, planning, and action."
  Also: "the SWM learns from every single action: every experience on the job goes into the map, the
  knowledge base, or the skills, and is used from the next action on." And: "a functional model of its world
  that lives outside the weights, one it can read, hypothesize, test, and evolve as the job changes."
- Transfer: "For this evaluation, one SWM is learned through the apprentice phase and used by all the models
  in the expert phase."
- Cost: "the inference cost per task decreases as the SWM grows… attributed to the more efficient
  representation of the world's states and the more stable skills that agents can call. Such compression, in
  turn, reduces the cognitive load on the agents…"
- Product: "Everything they learn goes into a symbolic world model of the job that your team can audit and
  correct… Put the SWM behind the model you choose, frontier or open-weight."
- OSWorld: "we did not use any task-specific information or verifiable feedback. The improvement comes solely
  from the SWM constructed via the agent's self-exploration of the environment."

### 2.5 ApprenticeBench: what it is, and whether anything is released

Sources:
- Blog https://neocognition.io/blog/apprentice-bench: "NeoCognition Team", "September 2026",
  sourceUpdatedAt 2026-09-10. Text is at `raw/A/apprenticebench_blog_text.txt`.
- Site https://apprenticebench.com: routes `/`, `/leaderboard`, `/changelog`, `/blog/apprentice-bench`. Data
  is at `raw/A/apprenticebench_com_leaderboard_and_changelog.js.txt`.
- A 52-minute YouTube trace, "Learning on the job | Claude Fable 5.1 in ApprenticeBench" (video
  4-FhrCBQLzI).

Setup (Verified):
- The world is the fictional "Acme Home Builders", a California construction company, in Odoo, doing the
  accounts-payable job. Historical posted bills run Nov '25–Apr '26. The agent also has the company handbook
  and the Odoo user tutorial.
- In May '26 the agent gets "immediate and comprehensive feedback from the AP manager on each bill". "From
  June onward… only sparse feedback at the month end."
- There are 100 tasks, each validated by two construction AP professionals.
- The CUA setting is primary; the API setting uses curated MCP tools over Odoo's backend APIs.
- Harness: Codex for OpenAI models, Claude Code for all others, plus CUA tools. A Linux workspace with Bash,
  filesystem, PDF tools and a browser.
- The default context window is 500K.
- Baseline learning is "memory notes… Markdown notes… via the built-in Read and Write tools."
- The grader raises "findings" per bill.
- Simulated vendors respond only when a specific issue is named. Contacts must be tagged with Odoo's
  @-mention feature.

Expert phase: it appears **only** in the SWM blog. Fig. 3 reads "Expert phase · Nov '26 – Mar '27 · 100
tasks · pure evaluation · new workflows and challenges, no feedback", and the blog says "We extended the
benchmark with the expert phase". It appears neither on apprenticebench.com nor on its leaderboard.

**Release status (Verified absence).**
- No environment, Odoo image, task stream, mentor simulation, grader, prompts or trajectories are linked
  from neocognition.io or apprenticebench.com.
- The site JS has no GitHub, Hugging Face or download links. Its external links are neocognition.io, X,
  LinkedIn, YouTube and the Sanity CMS API.
- The changelog (2026-11-13) refers to an internal artifact: "every world image has the same data, workflow,
  handbook and graders… Their re-runs use an updated world image".
- Access process: none is published beyond "Interested in ApprenticeBench, or in what we are building at
  NeoCognition? Write to us at apprenticebench@neocognition.io", plus a subscribe link promising emails when
  they "release new benchmark content".
- The partner form (`PartnerForm-DKj98xyE.js`) offers only "Design partnership" and "Business customer".
- There is no arXiv paper: an arXiv API search for "ApprenticeBench" returned 0 results.
- Third-party corroboration (not authoritative): `Aivoco-dev/apprenticebench-vision` @0abb1e4 (2026-11-11)
  says in its README: "This repository does not include the official Odoo environment, ordered invoices,
  mentor simulation, or grader… Contact `apprenticebench@neocognition.io` for evaluation access."

Leaderboard (asOf 2026-11-16, memory-notes runs on the 100 apprentice tasks):
- Opus 5.5: CUA 77% at $9.50, API 85% at $3.58.
- DeepSeek V4.1 Flash: API only, 34% at $0.42. The "1017" version scores 50% at $0.095.
- Qwen 3.8 27B: API only, 25% at $0.77.
- Haiku 5.5: CUA 6% at $3.23, API 6% at $0.64.
- Top of the board: Gemini 4 Carbon (API, 85%) and Opus 5.5 (CUA, 77%).

Discrepancy (Verified, unexplained): the SWM blog's Fig. 6 puts 23 tasks in May and ends the apprentice
phase in October. The ApprenticeBench timeline (`top-08` data) has 14 tasks in May and the 100th task in
Nov '26.

Environment ground truth useful to us (Verified, from the ApprenticeBench page):
- The human tester's handbook summary includes PM approval, Principal approval for bills of $10,000 or more,
  and Principal approval for **all** payment applications. The suggested wording is "Invoice [invoice
  number] has been coded and approved by the assigned PM…".
- A worked bill example: a wrong unit (gallons vs LNFT), a wrong rate, 0% tax where 9.125% applies, and an
  expired workers'-comp certificate that needs *continuous* cover.
- The cost-code "bundling principle": the same line takes different codes depending on what else is on the
  bill. There are 413 cost codes in the project.

### 2.6 Wayback Machine and GitHub (only public material checked)

- archive.org availability API (works): snapshots exist for neocognition.io/ (2026-04-22, 2026-09-11),
  /research, /blog, /blog/apprentice-bench (2026-09-11, 2026-09-13, 2026-12-04), apprenticebench.com
  (2026-09-11, 2026-12-02) and /leaderboard (2026-12-04). There is **no snapshot of the SWM blog URL** and
  none of its JS chunk. Every fetch from web.archive.org failed with "curl: (35) Recv failure: Connection
  reset by peer" (proxy log: `ws_closed_mid_exchange`), so archived bundles could not be compared.
- GitHub user search found the orgs `Neocognition`, `neocognition-oss` and `neo-cognition`.
  - `Neocognition` has one public repo, `.github`, cloned to `/home/user/swm_ext/Neocognition-dotgithub`
    @cccc5c3. Its profile points to **neocognition.ai, a French AI-training company, so it is unrelated**.
  - For `neocognition-oss` and `neo-cognition`, search returned 422 ("cannot be searched… do not exist or you
    do not have permission"), i.e. no visible public repos.
  - Org listing endpoints and github.com HTML pages are blocked in this session (HTTP 403, "sessions are
    bound to their configured repositories").
  - neocognition.io links no GitHub org, and the job board (Ashby API) has no technical detail.
  - Searches for "apprenticebench", "neocognition" and "symbolic world model" found no NeoCognition code.
  - Recent OSU-NLP-Group repos (since 2026-03) are ARLoop, SkillHarm, QUEST, Loop-Think-Generalize,
    EarlyExperience, D3-Gym and FREA. None is SWM-related.
- YouTube channel @NeoCognition-Labs has three videos: "Introducing NeoCognition" (EkbTevOpD4w), "Continual
  Learning is World Modeling." (vZQS6Ciga08), and the ApprenticeBench trace. The SWM video's
  description and captions could not be retrieved: the watch page returned HTTP 429, and a player-API attempt
  was denied by the session permission policy and not retried. **Follow-up: watch vZQS6Ciga08 by hand.** It
  may show more of the SWM than the blog mp4.
- X (@neocognition) and LinkedIn were not checked (login walls).

### 2.7 References resolved

| blog citation | resolved | code/data |
|---|---|---|
| Zheng et al., 2025 (programmatic skills) | arXiv 2504.07079, "SkillWeaver: Web Agents can Self-Improve by Discovering and Honing Skills", Boyuan Zheng, …, Yu Gu, …, Graham Neubig, Yu Su (2025-04-09) | github.com/OSU-NLP-Group/SkillWeaver (local clone f2a63d6); e.g. `skillnet/shopping/shopping_kb_post_code.py` L23–60 `get_complete_order_history` with a "Usage preconditions" docstring and try/except |
| Zheng et al., 2026 (ServeLearnBench) | arXiv 2610.07792, "ServeLearnBench: How Well Can Agents Self-Improve from Serving Experience?", Haizhong Zheng, Yizhuo Di, Ranajoy Sadhukhan, Shuowei Jin, Beidi Chen (2026-10-06); 53 environment windows, 7,718 tasks; harnesses RAG, Mem0, SkillOpt, Continual Harness, Prime | github.com/Infini-AI-Lab/ServeLearnBench (local clone 57aa919), infini-ai-lab.github.io/ServeLearnBench |
| Shepard & Salimans, 2026 (AutomationBench) | arXiv 2604.18934, "AutomationBench", Daniel Shepard, Robin Salimans (2026-04-21); REST-API cross-app workflows from Zapier patterns; abstract: "best frontier models currently score below 10%" (vs 56–77% in Fig. 7 on their 200-task subset) | github.com/zapier/AutomationBench (local clone 4a8e106; the URL is not on the arXiv page) |
| Yuan et al., 2026 (OSWorld 2.1) | arXiv 2606.29537, titled **"OSWorld 2.0: Benchmarking Computer Use Agents on Long-Horizon Real-World Tasks"** (Mengqi Yuan, Zilong Zhou, Xinzhuang Xiong et al.; v1 2026-06-28, v2 2026-07-13; 108 workflows); the abs page never says "2.1", and the "offline subset" is not defined in the blog | none on the abs page |
| Yao et al., 2024 (pass^k) | arXiv 2406.12045, "τ-bench", Shunyu Yao, Noah Shinn, Pedram Razavi, Karthik Narasimhan | github.com/sierra-research/tau-bench (local clone 59a200c) |

Other citations: NRC 2000; Chi, Feltovich & Glaser 1981; Tolman 1948; O'Keefe & Dostrovsky 1971; Behrens et
al. 2018; Anderson 1982; Kahneman 2011; Alibaba Cloud 2026 (Qwen 3.8 27B); Anthropic's Haiku 5.5 system card
(the "official" OSWorld baselines).

### 2.8 neocognition.io/research: every listed item

The page lists titles and links only, with no authors or dates (data block verbatim at
`raw/A/neocog_research_page_data.js.txt`). The blog index has exactly two posts: the SWM post (Dec 2026)
and ApprenticeBench (Sep 2026).

| category | item → link | paper (first authors, date) | code/data found on project page |
|---|---|---|---|
| Multimodal Perception | MMMU → mmmu-benchmark.github.io | 2311.16502, Xiang Yue et al., 2023-11 | github MMMU-Benchmark/MMMU; HF MMMU/MMMU |
| | SeeAct → osu-nlp-group.github.io/SeeAct | 2401.01614, Boyuan Zheng et al., 2024-01 | OSU-NLP-Group/SeeAct; HF osunlp/Multimodal-Mind2Web |
| | UGround → …/UGround | 2410.05243, Boyu Gou et al., 2024-10 | OSU-NLP-Group/UGround; HF osunlp/UGround-V1-Data |
| | RoboSpatial → chanh.ee/RoboSpatial | 2411.16537, Chan Hee Song et al., 2024-11 | NVlabs/RoboSpatial; HF chanhee-luke/RoboSpatial-Home |
| | BioCLIP → imageomics.github.io/bioclip | 2311.18803, Samuel Stevens et al., 2023-11 | Imageomics/BioCLIP; HF imageomics/TreeOfLife-10M |
| Memory | HippoRAG → arxiv 2405.14831 | Bernal Jiménez Gutiérrez et al., 2024-05 (NeurIPS'24) | OSU-NLP-Group/HippoRAG |
| | HippoRAG 2 → arxiv 2502.14802 | "From RAG to Memory: Non-Parametric Continual Learning for LLMs", Gutiérrez et al., 2025-02 (ICML'25) | OSU-NLP-Group/HippoRAG |
| | REMem → arxiv 2602.13530 | "REMem: Reasoning with Episodic Memory in Language Agent", Yiheng Shu et al., 2026-02 (ICLR'26) | none on abs page |
| Evaluation | Mind2Web → …/Mind2Web | 2306.06070, Xiang Deng, Yu Gu et al., 2023-06 | OSU-NLP-Group/Mind2Web; HF osunlp/Mind2Web |
| | Mind2Web 2 → …/Mind2Web-2 | 2506.21506, Boyu Gou et al., 2025-06 | OSU-NLP-Group/Mind2Web-2; HF osunlp/Mind2Web-2 |
| | AgentBench → arxiv 2308.03688 | Xiao Liu et al., 2023-08 (ICLR'24) | THUDM/AgentBench |
| | SWE-Bench Pro → labs.scale.com leaderboard | Scale AI | scaleapi/SWE-bench_Pro-os |
| | ApprenticeBench ("New") → apprenticebench.com | NeoCognition, Sep 2026 (no paper) | **none** (see §2.5) |
| Self-Improvement | Early Experience → arxiv 2510.08558 | "Agent Learning via Early Experience", Kai Zhang et al., 2025-10 (ICML'26) | OSU-NLP-Group/EarlyExperience (open-source reproduction; local clone) |
| | SkillWeaver → …/SkillWeaver | 2504.07079, Boyuan Zheng et al., 2025-04 | OSU-NLP-Group/SkillWeaver |
| Reasoning | Grokked Transformers → arxiv 2405.15071 | Boshi Wang, Xiang Yue, Yu Su, Huan Sun, 2024-05 | OSU-NLP-Group/GrokkedTransformer |
| | Adaptive Reasoning Model → team-arm.github.io/arm | 2505.20258, Siye Wu et al., 2025-05 | TEAM-ARM/ARM |
| Planning | LLM-Planner → …/LLM-Planner | (arXiv id not extracted from page; from memory 2212.04088, Song et al., ICCV'23; unverified) | OSU-NLP-Group/LLM-Planner |
| | WebDreamer → arxiv 2411.06559 | "Is Your LLM Secretly a World Model of the Internet?", Yu Gu et al., 2024-11 | (OSU-NLP-Group/WebDreamer, local clone) |
| | TravelPlanner → …/TravelPlanner | 2402.01622, Jian Xie et al., 2024-02 | OSU-NLP-Group/TravelPlanner; HF osunlp/TravelPlanner |
| Tool Use | LLMs in the Imaginarium → arxiv 2403.04746 | Boshi Wang et al., 2024-03 | microsoft/simulated-trial-and-error |
| | LLM Middleware → arxiv 2402.14672 | "Middleware for LLMs", Yu Gu et al., 2024-02 (EMNLP'24) | none on abs page |
| Safety | RedTeamCUA → …/RedTeamCUA | 2505.21936, Zeyi Liao et al., 2025-05 | OSU-NLP-Group/RedTeamCUA |
| | Unintended Behavior → …/AutoElicit | (arXiv id not resolved) | OSU-NLP-Group/AutoElicit |
| | WebGuard → scale.com/blog/webguard | 2507.14293, Boyuan Zheng et al., 2025-07 | OSU-NLP-Group/WebGuard; HF osunlp/WebGuard |

---

## 3. Question-by-question: what can be established

| # | question | what public evidence shows | grade |
|---|---|---|---|
| 1 | Structure of the SWM | Three parts: map of the software, knowledge of the business, programmatic skills; "written as structured files and code"; "lives outside the weights"; auditable and correctable by the customer's team. File layout and schema are not shown. | Verified (parts, files+code); Unknown (schema) |
| 2 | Environment map format | Content claimed: "what each button is for, how it responds to actions, and spatial arrangement". Entries in the video are named by app screen or record type (Bill form, Notices, Vendor record, Purchase order, Bills list) and appear the first time the agent visits that screen. Fig. 9's Software answer shows UI-level procedures ("click the row's trash icon, then click 'Save manually'") and constraints ("won't delete a line that has already been billed"). | Verified (claims, labels); Strongly supported (organised per screen/record with procedures and constraints); Unknown (format) |
| 3 | How observations become knowledge | Every step goes round "work → learn → consolidate → use"; "every experience… goes into the map, the knowledge base, or the skills, and is used from the next action on". In the video, knowledge entries are added mid-task (Company policies, while reading the Notices channel) and right after review feedback (Who signs off, Vendor documents). Fig. 9 answers cite notices by date and tasks by number. | Verified (loop, timing); Strongly supported (provenance kept); Unknown (prompts, consolidation algorithm, whether a separate consolidator agent exists; the diagram says "Agents", plural) |
| 4 | How policies and tacit rules are inferred | Sources named: "historical data, feedback, and colleagues". A review failure becomes a rule (Who signs off → task 5 asks the owner "Per company policy"). The Reasons answer shows an induced principle with a rationale and usage statistics ("never been used", "June review confirmed"). | Verified (sources, example); Inferred (some induction-from-history step with evidence counts); Unknown (mechanism) |
| 5 | How software transitions are represented | Only "how it responds to actions" and one recorded transition with provenance ("done on PO 120 in task 72, and Odoo logged the total dropping from $88,758.86 to $79,729.15"). | Verified (that transitions are recorded with provenance); Unknown (representation) |
| 6 | How skills are synthesized | Written by the agent during work: the first skill appears in task 1 after about 4 s of the replay (about 8 min real time at 120×), and more in task 2. They are cited as "programmatic skills (Zheng et al., 2025)" (SkillWeaver: propose, practice, distill into an API, test). Whether NeoCognition practices or verifies skills before saving them is not stated. | Verified (written online, mid-task); Strongly supported (lineage from SkillWeaver); Unknown (procedure) |
| 7 | How pre/postconditions and exceptions are represented | One sentence only: skills "embody… processes, exception handling logic, pre- and postconditions, and operations based on the map". No example. SkillWeaver precedent: "Usage preconditions" in docstrings plus try/except in Python. | Verified (claim); Unknown (form) |
| 8 | What the skill DSL looks like | "executable programs in a domain-specific language". Names only: Look up bills, Message and follow up, Draft a bill, Verify vendor documents. No code anywhere in public artifacts. | Unknown |
| 9 | Retrieval at inference | Only the "use" arrow, plus video highlighting of the map and knowledge chips that a skill uses. Nothing on indexing or selection. | Unknown (Inferred: skills reference map and knowledge entries) |
| 10 | Update after an action | "used from the next action on"; map chips appear within the step that first visits a screen. | Verified (granularity claim); Unknown (mechanism) |
| 11 | Contradiction handling and revision | SWM is "one it can read, hypothesize, test, and evolve as the job changes". The Facts answer keeps **dated versions** of a changing tax rate (9.5% → 8.5% from the 2026-06-22 notice → 9.125% from the 2026-09-01 notice) instead of overwriting. The ApprenticeBench world deliberately changes policies ("Tax returns to 9.125%. Owner sign-off threshold returns to $10,000."). The SUPERSEDED-marking and hypothesis-until-second-confirmation behaviours on the ApprenticeBench page belong to **memory-notes** agents, not the SWM. | Strongly supported (time-versioned facts); Unknown (revision algorithm) |
| 12 | Compression | Claimed "compressive (SWM) vs. expansive (memory notes)". Indirect evidence: SWM learning cost per task falls (3.37 → 2.71) while notes rise (8.21 → 10.98); own actions per task fall 74 → 3 → 0 as skill runs take over. SWM size is never reported. For contrast, notes reach 192k words in 122 files for Fable 5.1, 22k words in 61 files for GPT-6 Astra, and 2,771 words for the human tester. | Verified (claims, cost curves); Unknown (size, mechanism) |
| 13 | Predictive and counterfactual QA | 150-question exam (5 kinds × 30), about situations often never encountered. Opus 116/150 with the SWM vs 26 without; DeepSeek 111 vs 20. The answers predict other actors' behaviour (auto-reply, successor) and the grader's verdict (month-end review). How the model is given the SWM for QA (whole files, retrieval, or skill simulation) is not stated. | Verified (results, examples); Unknown (mechanism) |
| 14 | Why learning gets cheaper | Blog's explanation: a more efficient state representation plus "more stable skills", which reduce cognitive load (a "virtuous cycle"). Mechanistically visible: skill runs replace reasoned actions (Fig. 2) and lower thinking effort loses little (Fig. 5). | Verified (claims, data); Inferred (cost falls mainly because skill calls replace LLM-reasoned GUI steps) |
| 15 | Which components need a frontier model | Not stated. Small models *use* a prebuilt SWM well (80–86%). There is no evidence that a small model can *build* one on ApprenticeBench. On other benchmarks the "With an SWM" points exist for DeepSeek, GLM and Qwen, but who built those SWMs is not stated. | Unknown |
| 16 | Transfer across models; which model built it | "one SWM is learned through the apprentice phase and used by all the models in the expert phase" (Verified). Builder: Fig. 6 shows apprentice-phase learning only for "Opus 5.5 with an SWM". Fig. 8's SWM learning-spend checkpoints are identical for the Qwen and DeepSeek panels: one learning run, with snapshots after each month evaluated by both models, ending at $312.19 = "$312 in-situ learning run". The spend scale (~$3/task) fits Opus 5.5, not Qwen or DeepSeek. Caveat: Fig. 6's Opus+SWM running mean ($2.71 × 100 = $271) does not equal $312.19, so either the costs are counted differently or the runs differ. Transfer mechanism = the SWM is files and code read by another model (Inferred). Baselines differ between figures: Fig. 1 uses each model's *own* notes, Fig. 5 uses *Opus's* notes. | Verified (one SWM shared); Strongly supported (built by Opus 5.5); Inferred (how it is loaded) |
| 17a | ApprenticeBench protocol | Apprentice phase: 100 tasks with history, handbook and tutorial; per-task feedback in May, month-end notes after. The blog's Fig. 3 says "May–Oct '26 · 100 tasks · online learning · feedback on every task, then monthly". Expert phase: "Nov '26 – Mar '27 · 100 tasks · pure evaluation · new workflows and challenges, no feedback", described as "distribution shifts as well as challenges unseen in the apprentice phase". Opus and DeepSeek get 4 tries (pass^4 reported), others 1. Cost is at list prices. The human reference is estimated from the apprentice phase. Not stated for SWM runs: CUA vs API setting, harness, and whether the SWM keeps learning during the expert phase ("pure evaluation" implies not). Evidence on the setting conflicts. DeepSeek V4.1 Flash and Qwen 27B appear only in the API leaderboard, which suggests the API setting. The Fig. 1 baseline costs (Opus $12.29, Haiku $3.13) are closer to CUA leaderboard costs (Opus $9.50, Haiku $3.23) than to API costs, and the replay is GUI. | Verified (stated parts); Unknown (setting, harness) |
| 17b | OSWorld 2.1 protocol | "Agents explore each task's desktop environment without being told the task"; no task-specific information or verifiable feedback; score = partial credit; "offline subset" is undefined; Opus and Haiku baselines are "official" (system card). The arXiv paper is titled OSWorld **2.0** (108 workflows). | Verified (stated); Unknown (subset definition, exploration budget) |
| 17c | AutomationBench protocol | "200 of the 600 public tasks"; "Learned online on 100 tasks; Opus, GLM, and DeepSeek V4.1 Flash are each tested on 100 held-out tasks"; 47 simulated SaaS tools. Which 200 tasks, how the split was made, and whether a single SWM was shared are not stated. | Verified (stated); Unknown (split) |
| 17d | ServeLearnBench protocol | "Learned online from serving feedback; tested on each scenario's test set"; 9 scenarios, 7,718 tasks; compared with the best CL harness reported in the paper at the same model and thinking effort; Opus 5 instead of 5.5. | Verified (stated); Inferred (one SWM per model and scenario) |

---

## 4. Recommendations for our architecture (labelled)

1. **Three stores plus a skill library on disk, all plain files the model can read** (Verified as NeoCognition's
   design). Keep map, knowledge and skills separate. Organise map entries per application screen or record
   type (Strongly supported) and include button-level procedures, constraints and observed transitions
   (Verified content type).
2. **Every entry carries provenance and validity time**: source (notice, review, task id), effective date,
   and evidence counts for induced rules (Strongly supported by the Fig. 9 answers). Revise by adding dated
   versions, not by overwriting. This is what makes "Facts" questions about past dates answerable.
3. **Turn review feedback into a knowledge entry and a skill guard right away**: "Who signs off" is added
   after the task 1 failure and enforced in task 5 (Verified). Concretely, a failed review should create or
   modify (a) a rule entry and (b) a precondition or checklist step inside the relevant skill (Inferred).
4. **Skills as executable programs with explicit pre/postconditions and exception handling, written
   mid-task** (Verified claim). Start from the SkillWeaver format (Playwright `async def` + docstring
   preconditions + try/except; the format is Verified in code, its use by NeoCognition is Inferred) and
   add machine-checkable pre/postconditions over map and knowledge entries. The four skills in the video
   (look up, draft, verify documents, message and follow up) are a good minimal target set for an AP domain
   (Verified names).
5. **Measure what they measure**: own actions vs skill runs per task, learning cost per task over time,
   pass^k gap, cost at several thinking efforts, a held-out "expert" set with no feedback, and a QA exam over
   five kinds (Facts/States/Reward/Reasons/Software) (Verified protocol). These are cheap to replicate on
   AutomationBench and ServeLearnBench, which are public.
6. **Build with a strong model, run with a cheap one**: replicate "one SWM built once, read by many models"
   (Verified claim; builder Opus 5.5 Strongly supported). For our budget, build with a mid-tier model and
   evaluate with DeepSeek V4.1 Flash. Whether a small model can *build* a useful SWM is open (Unknown) and is
   a worthwhile experiment.
7. **Do not plan on ApprenticeBench.** It is unavailable (Verified). Use its public description, the worked
   bill example and the human tester's notes (in `raw/A`) to design an Odoo-like proxy task stream if an
   accounting domain is wanted (Inferred).
8. **Do not quote the expert-phase protocol as CUA or API.** It is not disclosed (Unknown). Treat our
   numbers as not comparable to Fig. 1.

## 5. What I ran

- curl through the session proxy: the blog HTML, 7 JS chunks, CSS, video (2 sizes), posters, thumbnails, og
  image; apprenticebench.com HTML and bundle; robots.txt and sitemap.xml; 14 arXiv abs pages plus arXiv API
  queries; 15 project pages; the Ashby public job-board API; archive.org availability API.
- Python (`-I`) scripts in the scratchpad parsed template literals and `JSON.parse` blobs. ffmpeg extracted
  frames (1 fps full frames, 2 fps SWM-panel crops, 3–5 fps skill-badge crops). The frames were read by eye;
  no OCR.
- `git clone` (public): `Neocognition/.github` @cccc5c34c29f921eb8e35dd71bf59aaff5d23e66 (2026-03-17, an
  unrelated company) and `Aivoco-dev/apprenticebench-vision` @0abb1e4de404db07233101e7f8384cc33530e3f1
  (2026-11-11, third party, README only used) into `/home/user/swm_ext/`.
- Failures:
  - web.archive.org: TLS connection reset on every attempt.
  - GitHub org and HTML endpoints: 403, session-bound.
  - YouTube watch page: 429.
  - YouTube player API: the call was denied by the permission policy and not retried.
  - X and LinkedIn: not attempted.
- LLM spend: $0.

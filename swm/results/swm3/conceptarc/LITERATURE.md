# ConceptARC: protocol, published results, and local data (sourced)

Compiled 2026-12-18. Every number below was read from the primary source cited (PDF text extracted with pdftotext, or bar labels read off a rendered figure where stated). "Test input" = one of the 3 test grids of a task. The corpus has 160 tasks x 3 = 480 test inputs (plus 16 Minimal tasks x 3 = 48 test inputs). Several papers say "480 tasks" when they mean 480 test inputs.

## 1. Official protocol (Moskvichev, Odouard, Mitchell 2023, arXiv 2305.07141 v1 = only arXiv version; TMLR 08/2023)

Source: https://arxiv.org/pdf/2305.07141

- Unit of scoring is the **test input**, not the task. "Both humans and machine solvers are allowed three guesses for each test input, and a solver (human or machine) is considered correct on a test input if one of the three guesses is correct." (Sec. 4)
- Per-concept score = fraction of the 30 test inputs solved. For humans: "the accuracy on a given test input is the fraction of participants who correctly solved that test input", averaged over the 30 inputs. For programs and GPT-4: "simply the fraction of test inputs in each concept group that were correctly solved by the program."
- The paper's Table 1 gives **only per-concept** accuracies, no overall figure. The overall numbers people quote (91 / 52 / 25 or 19) come from Mitchell et al. 2023 or from averaging Table 1.
- Humans: "participants were give three attempts to solve each test input". Each participant saw one test input per task, with about 17 tasks per person. The first 2 tasks were training tasks with unlimited attempts, and 3 were Minimal attention checks. 482 people started and 415 remained in the final sample (55 excluded for bad explanations, 12 for failing 2 or more minimal tasks). "each test input was given to at least 8 participants (with one exception, which was given to only 7 participants)". (In data.xlsx, 2 corpus test inputs have 7 participants.)
- **Minimal tasks are excluded.** The paper says: "we did not include performance on the minimal tasks in the results given in Section 4". The README says: "We did not include the Minimal Tasks in reporting our results on LLMs or on humans."
- ARC-Kaggle programs: the 1st-place program (icecuber, github.com/top-quarks/ARC-solution) and the 2nd-place program (github.com/alejandrodemiquel/ARC_Kaggle) were run "in the same text-based format used in the ARC-Kaggle competition", with 3 predictions per test input.
- GPT-4 (text only, zero-shot): model "gpt-4", "temperature was set to 0". The system message reads "You are a helpful assistant that solves analogy making puzzles. Only give the answer, no other words or text." The user message reads "Let's try to complete the pattern:", followed by `input 1: [r0] [r1] ...`, `output 1: ...`, and so on, ending with the test input as `input k:` and an empty `output k:` (Fig. 3). Each row is a space-separated list of color integers in brackets. Section 7 does not describe how three guesses were drawn from GPT-4. The sheet records one CORRECT/INCORRECT per test input, so "pass@3" for GPT-4 rests only on the general Sec. 4 sentence (see Uncertain).
- Mitchell, Palmarini, Moskvichev 2023 (https://arxiv.org/pdf/2311.09247 v3) used a one-shot prompt adapted from Wang et al. 2023 (Hypothesis Search) with gpt-4-0613: "If GPT-4 responds with an incorrect answer, we repeat a request for it to supply a different answer, for a maximum of three guesses". This is explicit pass@3 by re-asking. GPT-4V (gpt4-vision-preview) was tested only on the 48 minimal test inputs, with one image per grid, and was asked for a natural-language description of the output grid rather than an integer grid.
- Beger et al. 2025/26 (arXiv 2510.02125) use **pass@1** for both models and humans: "Due to resource constraints, we report pass@1 results for both AI models and humans." The prompt is a variant of the ARC-Prize o3-preview prompt. The model returns JSON with a rule and the grid. A grid counts as correct "only if it exactly matched the ground-truth solution ... and was returned in the requested format". There are 480 independent API calls per setting, and "each out of 30 grids" per concept.
- Data versions: the local clone (HEAD 0e67da6, 2026-02-10, "Fixed error in demonstration 2 of Order5") already contains corrected AboveBelow3, InsideOutside8 and InsideOutsideMinimal (identical to neoneye's `_v2` fixes, GitHub issues #3 and #4) and the Order5 fix. The 2023 evaluations used the pre-fix files. Beger et al. App. P: removing Order5 changes results negligibly. Corpus demonstrations per task: 1 (1 task), 2 (75), 3 (61), 4 (22), 5 (1). Every corpus task has 3 test inputs.

## 2. Published results on the 480 corpus test inputs

Unit = per test input unless stated. "Clean?" flags whether the evaluated system plausibly saw ConceptARC in training or development.

| System | Modality | Attempts | Accuracy | Unit | Source | Clean? |
|---|---|---|---|---|---|---|
| Humans (MTurk + Prolific, 415 people) | visual | 3 | **0.91** (per-concept 0.83–0.97); recomputed from the sheet: 91.05% mean of per-input fractions, 90.87% pooled over 4,195 attempts | per test input | 2305.07141 Table 1; 2311.09247 ("overall accuracy of humans was 91%") | n/a |
| Humans, first attempt only (Prolific, unpublished data) | visual | 1 | **73.0%** | per test input | 2510.02125 v5 Table 1 | n/a |
| ARC-Kaggle 1st place (icecuber, 142-op DSL search) | text (JSON) | 3 | Table 1 implies 246/480 = **51.25%**; data.xlsx gives 249/480 = **51.9%**; Mitchell 2023: "52%" | per test input | 2305.07141 Table 1; 2311.09247 | yes |
| ARC-Kaggle 2nd place (50-op genetic search) | text | 3 | 136/480 = **28.3%** (Table 1 and sheet agree) | per test input | 2305.07141 Table 1 | yes |
| GPT-4 zero-shot, T=0 | text | Table 1 + sheet: 1 recorded outcome; paper says 3 allowed | 92/480 = **19.2%** ("0.19 for temperature zero") | per test input | 2305.07141 Table 1; 2311.09247 | yes |
| GPT-4 zero-shot, T=0.5 | text | as above | 118/480 = **24.6%** ("0.25 for temperature 0.5") | per test input | 2311.09247 (number not in arXiv v1 of 2305.07141; present in data.xlsx) | yes |
| GPT-4 (gpt-4-0613) one-shot, T=0 and T=0.5 | text | 3 (re-ask) | **0.33** at both temperatures | per test input ("480 tasks") | 2311.09247 Table 1 | yes |
| GPT-4V zero-shot / one-shot | visual | not stated | **0.25 / 0.23**, *48 minimal test inputs only* | minimal only | 2311.09247 Table 2 | yes |
| o3, low / medium effort | text | 1 | **68.3 / 77.1%** | per test input | 2510.02125 v5 Table 1 | not stated (API) |
| o3, low+tools / medium+tools | text | 1 | **67.9 / 75.6%** | per test input | same | API |
| o3, low / medium / low+tools / medium+tools | visual | 1 | **6.7 / 5.6 / 18.1 / 29.2%** | per test input | same | API |
| o4-mini medium, no tools / with tools | text / visual | 1 | **70.8 / 8.1%**; with tools **77.7 / 25.0%** (low effort: 52.1 / 3.8, +tools 57.3 / 6.7) | per test input | 2510.02125 Table 2 and 3 | API |
| Claude Sonnet 4 (16K thinking), medium / +tools | text | 1 | **60.2 / 55.0%** (60.2 rises to 72.5% if malformed formats are accepted) | per test input | 2510.02125 Tables 1 and 3 | API |
| Claude Sonnet 4, medium / +tools | visual | 1 | **5.2 / 6.9%** | | same | |
| Gemini 2.5 Pro (16K thinking), medium / +tools | text / visual | 1 | **66.0 / 60.4%** text; **4.2 / 5.8%** visual | per test input | same | API |
| GPT-4o / Llama 4 Scout / Qwen2.5-VL-72B (T=0) | text / visual | 1 | **14.6/0.0**, **6.7/0.0**, **9.2/0.0** (GPT-4o +tools 8.3/0.2) | per test input | 2510.02125 Table 2 | |
| Qwen3.5-27B (thinking; T=1.0, 49K reasoning budget, vLLM) | text | 1 (mean of 3 seeds) | **86.67 ± 0.95%** | per test input | ConceptARC at Scale, 2611.06732 Table 4 | authors: "we cannot rule out training-data contamination" (same model scores 63.48% on new ConceptARC-100) |
| Gemma-4-31B / Qwen3.5-9B / GPT-OSS-120B (high) / GPT-OSS-20B / Qwen3-32B / Qwen3-8B / Phi4-Reasoning-Plus | text | 1 (3 seeds) | 79.03 / 70.56 / 74.86 / 62.01 / 25.56 / 13.89 / 22.57% | per test input | 2611.06732 Table 4 | same caveat |
| Qwen3.6-27B (2-stage: induce rule, then execute; T=1.0, 32K tokens) | integer grids / grids + renders + photos | 1 | **70.63% / 78.33%**; tasks with all 3 correct: 77/160 → 96/160 | per test input (+ per task) | Photo-ConceptARC, 2612.11249 Table 1 | "training disclosures do not say whether ConceptARC was included" |
| Gemma 4 31B / Muse Glimmer 30B / GLM-4.6V-Flash (same setup) | integer grids → best condition | 1 | 66.46→77.50 / 67.92→74.58 / 7.71→11.25% | per test input | same | same |
| ARChitects Product-of-Experts (Mistral-NeMo-Minitron-8B, fine-tuned on RE-ARC only, + per-task TTT, 16x augmentation, DFS T=9%, PoE rescoring) | text | 2 | **73.3%** ("73.3% 2-guess accuracy on ConceptARC") | fractional per task (1/3 per test input) = per test input; repo script loads neoneye's ConceptARC folder, which **includes the 16 Minimal tasks** (176 tasks / 528 inputs) | Franzen et al. ICML 2025, 2505.07859 §5.5; script `evaluate_NemoReArc1200_on_ConceptARC_16x_dfs0.090_with_ttt.py` | trained on RE-ARC only "to minimize conceptual leakage" |
| BARC (Li et al. 2024): induction / transduction / ensemble (Llama-3.1-8B-based, trained on ARC-Potpourri) | text | 3 | **41.7 / 61.9 / 66.7%** ("All tasks pass@3", read from the bar labels of Fig. 10; same figure shows GPT4 19.1, IceCube 51.2) | per test input (inferred: GPT-4 19.1 = 92/480) | 2411.02272 Fig. 10 | not stated |
| VARC-ViT-18M (ARC-1 trained) + Full-TTT / Embed-TTT / Embed-Full-TTT | visual-grid ViT | 1 / 2 | pair level (480): p@1 **47.1 / 24.0 / 49.8%**, p@2 **53.8 / 33.3 / 57.1%**; task level (160, all 3 correct): p@1 23.8 / 8.8 / 28.1%, p@2 32.5 / 14.4 / 37.5% | both | Implicit Rule Induction w/ Test-Time Task Embeddings, 2609.21181 Table 2 | trained on ARC-1 train |
| Qwen2.5-7B SFT on program-synthesized data (Wang & Huang, CCL 2025) | text | 1 (T=0) | **26%**; own gpt-4-0613 run 22%; gpt-4o-mini 10%; Llama-3-8B 3% | per test input ("30 problems each") | aclanthology.org/2025.ccl-1.69 Table 5 | synthetic ARC-style data |
| DiARC (DPO on negatives) on Qwen3-4B "SFT (Sorokin & Puget 2025)" = NVARC init | text | 1 ("single-response exact-match") | SFT init **96.46%** → DiARC **97.29%**; Minitron-8B (ARChitects SFT) 60.42 → 62.71; Llama-3.2-3B 58.13 → 59.17 | per test input (inferred: values = n/480) | 2606.26530 Table 2 | **No**: preference data built from ConceptARC "official training sets" (12,000 samples; ConceptARC has no train split); NVARC training data unverified |
| BDH-CQ 150M (non-transformer) | text | 1 / 2 | pairs: p@1 **69.17%** (332/480), p@2 **77.92%** (374/480); tasks: p@1 45.63%, p@2 59.38% (95/160) | both | 2608.09888 Table 1 | **No**: training data "combines ... ConceptARC (Moskvichev et al., 2023)" |
| FairlySymbolic (evolutionary symbolic, 55-action DSL) | text | 2 (16 voted searches, 600 s/task) | **36.9%** before ConceptARC-driven DSL extensions → **99.4%** after | per test input | "Ceci n'est pas une pipe", 2611.13831 Table 5 / Fig. 7 | **No** for 99.4% (ConceptARC was the development set) |
| VSA neurosymbolic solver (Joffe & Eliasmith) | text | not stated (single program) | 20.5% over all 176 tasks incl. minimal; corpus-only per-concept mean = **17.3%** (83/480, computed from Table 8); task-level 11.4% (incl. minimal) | per test input ("queries") | 2511.08747 Table 8 (npj 2026) | yes |
| CodeIt (CodeT5-220M, ARC-trained) | text | 3 (T=0 and T=1) | per-concept bars only (Fig. 8); **no overall number in text** | per test input | 2402.04858 App. C | yes |

**Strongest published results, by condition:**
- Any setting, held-out: **Qwen3.5-27B 86.67% pass@1** (27B open model, thinking, T=1.0, top-p 0.95, top-k 20, 65,536-token output budget of which 49,152 is reasoning, vLLM, mean of 3 seeds). The authors themselves suspect contamination.
- Clean pass@1 among API models: o4-mini medium+tools 77.7% and o3 medium 77.1% (text). Compute is undisclosed: 480 OpenAI API calls per setting.
- Pass@2 with a training set that excludes ConceptARC: ARChitects PoE **73.3%** (8B model). The initial fine-tune took 98 H100-GPU-hours, per-task TTT runs on an RTX 4090, and the reported cost is about $0.02 per task on ARC. The denominator probably includes the minimal tasks.
- Higher numbers (97.29% DiARC, 99.4% FairlySymbolic, 77.92% BDH-CQ) are **not held-out**. Each trained on or developed against ConceptARC.

## 3. Continual or sequential learning on ConceptARC

I found **no published study** that trains or evaluates continual or sequential learning across ConceptARC concept groups (no concept-ordered stream, no leave-one-concept-out, no forgetting or forward-transfer metrics). The nearest work:
- Derksen 2025, KTH MSc thesis (https://www.diva-portal.org/smash/get/diva2:1988421/FULLTEXT01.pdf). It runs LoRA TTT per concept group vs over all of ConceptARC at once (179 neoneye files, including minimal and duplicate versions). NeMo-Minitron-8B with augmentation: "50.4% aggregated and 25.6% per-concept", up from 12.1 / 12.0. **Not a valid score**: "the model sees the test output Yc during finetuning".
- Implicit Rule Induction w/ Test-Time Task Embeddings (2609.21181). It does concept classification from task embeddings by 5-fold CV (8 tasks per concept to fit, 2 held out): 60.6% (chance 6.2%). Nearest-neighbor ConceptARC→ARC-1 concept assignment agrees with manual labels 36.3% (29/80) on ARC-1 test.
- BDH-CQ (2608.09888) compares concept-grouped vs concept-mixed request batches at inference, with a frozen model. The task p@2 profile was "nearly unchanged" (95 vs 96 of 160). This is not learning, and ConceptARC was in its training data.
- ConceptARC at Scale (2611.06732; data at huggingface.co/datasets/mainlp/ConceptARC-100) has 1,600 generated tasks (100 per concept, 10 test queries each). It could supply a concept-structured stream. Models trained from scratch on it: VARC 17.59%, TRM 7.43% per query. With 24 support examples per task, VARC reaches 77.4% query accuracy.
- Continual-ARC (2611.14505) is a lifelong stream built from the three ARC-AGI editions, not ConceptARC. It reports that "Harness-based methods gain little or nothing on unseen tasks, whereas weight-based learning shows substantial gains."
- ConceptARC as training data: HRM (per ARC Prize analysis, https://arcprize.org/blog/hrm-analysis) and TRM (2510.04871: "We also augment our data with the 160 tasks from the closely related ConceptARC dataset") train on it. Removing the ARC-1 train set and ConceptARC together cut HRM from 41% to 31% pass@2 on ARC-AGI-1 eval; the effect of ConceptARC alone was not isolated.

## 4. Local data.xlsx, sheet "Machine Solver Performance": encoding and recomputed accuracies

Encoding:
- Row 1 is the header and row 2 is blank. There are 528 data rows: 176 task files x 3 test inputs, i.e. 160 corpus tasks (480 rows) plus 16 `*Minimal.json` tasks (48 rows).
- Columns: `Task File`, `Test Input Index` (0/1/2), `First Place ARC-Kaggle`, `second-place_indices`, `ensemble_indices`, `third-place_indices`, `Second Place ARC-Kaggle`, `GPT-4, Temperature 0`, (empty), `GPT-4, Temperature 0.5`, (empty).
- Correctness is the string `CORRECT` or `INCORRECT` in the four solver columns. Each cell already aggregates attempts (per the paper, correct if any of 3 guesses matched).
- `second-place_indices` = which of the 2nd-place program's 3 guesses matched (1-based; int or comma string such as "1, 2, 3"). It is non-null for exactly the 159 rows where `Second Place` is CORRECT.
- `ensemble_indices` and `third-place_indices` are **undocumented** in paper and README. ensemble_indices: 291 non-null rows (252/480 corpus). Index 1 or 2 almost always coincides with 1st-place CORRECT (222/223), which suggests slots 1–2 hold the 1st-place top-2 guesses and slot 3 holds another program's guess. That is an inference only. third-place_indices: 67 non-null (52/480 corpus); no third-place program is mentioned in the paper.
- No per-attempt information exists for the 1st-place program or GPT-4.
- Human sheet: `NumberOfTimesSolved`, `NumberOfTimesFailedAfter3Attempts`, `TotalAttempts` (= participants; solved + failed = total in every row), and `Accuracy` (formula C/E). Participants per corpus input range from 7 to 23.

Per test input, corpus only (n = 30 per concept, 480 total). The Minimal rows are listed separately at the bottom.

| Concept | 1st Kaggle | 2nd Kaggle | GPT-4 T0 | GPT-4 T0.5 | ensemble_idx non-null | third_idx non-null | Humans (sheet) |
|---|---|---|---|---|---|---|---|
| AboveBelow | 21 (0.70) | 10 (0.33) | 7 (0.23) | 11 (0.37) | 21 | 1 | 0.905 |
| Center | 15 (0.50) | 6 (0.20) | 10 (0.33) | 10 (0.33) | 15 | 4 | 0.943 |
| CleanUp | 15 (0.50) | 6 (0.20) | 6 (0.20) | 8 (0.27) | 15 | 3 | 0.974 |
| CompleteShape | 14 (0.47) | 9 (0.30) | 7 (0.23) | 7 (0.23) | 15 | 1 | 0.851 |
| Copy | 7 (0.23) | 8 (0.27) | 7 (0.23) | 8 (0.27) | 7 | 0 | 0.936 |
| Count | 18 (0.60) | 12 (0.40) | 4 (0.13) | 5 (0.17) | 20 | 2 | 0.880 |
| ExtendToBoundary | 23 (0.77) | 14 (0.47) | 2 (0.07) | 3 (0.10) | 23 | 1 | 0.934 |
| ExtractObjects | 13 (0.43) | 13 (0.43) | 1 (0.03) | 2 (0.07) | 15 | 6 | 0.863 |
| FilledNotFilled | 22 (0.73) | 13 (0.43) | 5 (0.17) | 8 (0.27) | 23 | 6 | 0.959 |
| HorizontalVertical | 13 (0.43) | 3 (0.10) | 8 (0.27) | 10 (0.33) | 13 | 1 | 0.911 |
| InsideOutside | 17 (0.57) | 3 (0.10) | 3 (0.10) | 5 (0.17) | 16 | 6 | 0.909 |
| MoveToBoundary | 11 (0.37) | 9 (0.30) | 6 (0.20) | 6 (0.20) | 11 | 1 | 0.910 |
| Order | 8 (0.27) | 7 (0.23) | 8 (0.27) | 8 (0.27) | 8 | 0 | 0.828 |
| SameDifferent | 16 (0.53) | 5 (0.17) | 5 (0.17) | 8 (0.27) | 16 | 6 | 0.883 |
| TopBottom2D | 18 (0.60) | 17 (0.57) | 7 (0.23) | 11 (0.37) | 19 | 9 | 0.954 |
| TopBottom3D | **18 (0.60)** (paper: 0.50) | 1 (0.03) | 6 (0.20) | 8 (0.27) | 15 | 5 | 0.929 |
| **Overall /480** | **249 (51.88%)** | **136 (28.33%)** | **92 (19.17%)** | **118 (24.58%)** | 252 (52.50%) | 52 (10.83%) | **91.05%** |
| Per task (all 3 inputs correct) /160 | 44 (27.5%) | 22 (13.75%) | 7 (4.4%) | 11 (6.9%) | | | |
| Minimal /48 | 39 (81.25%) | 23 | 20 | 22 | | | 96.8% pooled |

Other figures from the sheet:
- Oracle 1st OR 2nd: 285/480 = 59.4%.
- 2nd place by guess rank: first guess 81/480 = 16.9%, within 2 guesses 119/480 = 24.8%, within 3 guesses 136/480.
- All columns match paper Table 1 except 1st-place TopBottom3D. TopBottom3D9 (all 3 inputs) is CORRECT in the sheet but has no ensemble index, and Table 1's 0.50 implies they were counted wrong. That gives 246/480 (51.25%) in the paper vs 249/480 (51.9%) in the sheet.

## Uncertain / could not verify

- Whether GPT-4 in Moskvichev 2023 really got 3 guesses. Sec. 4 says all solvers got three. Sec. 7 describes one T=0 zero-shot prompt and the sheet stores a single outcome. Beger v1 (footnote 4) and BARC describe Moskvichev as pass@3. I could not confirm the actual procedure.
- The TMLR camera-ready (openreview 8ykyGbtt2q) could not be fetched (browser check). The GPT-4 T=0.5 figure (0.25) is attributed to Moskvichev et al. by Mitchell 2023 but is not in arXiv v1; it is in data.xlsx.
- The meaning of the `ensemble_indices` and `third-place_indices` columns is undocumented.
- PoE 73.3%: the denominator is inferred from the released script (neoneye folder including Minimal tasks). The paper does not state it.
- DiARC: exactly which ConceptARC data entered preference training, and whether NVARC's SFT data contains ConceptARC, could not be verified. Treat 96–97% as non-held-out.
- BARC: numbers were read from figure bar labels, and whether TTT was used for the ConceptARC run is not stated in the text. CodeIt: figure only, no overall number.
- Beger et al. internal inconsistencies: the per-concept appendix tables average to 76.0% (o3 medium+tools text) and 78.1% (o4-mini) vs headline 75.6 / 77.7. o3 low visual is 6.7 in Table 1 vs 6.5 in Table 3. Human per-concept values for MoveToBoundary and Order differ between App. Tables 8 and 9.
- A third-party summary claimed "o3 falls to 44.4%" in the visual modality. It is not supported by any version of 2510.02125 I read (best o3 visual = 29.2%).
- I found no ConceptARC results for GPT-5.x, Gemini 3.x, Claude Opus 4.x, HRM/TRM (on the original set), or CompressARC.

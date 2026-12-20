# Amendment I1 results: learned growth of the representation (DEV)

Invention runs (v3: seed-first feedback, wider probation checks) against their no-invention controls (`L1_main`, `L1_shuf`; same code, order and schedule). Auto-generated tables (`ws_invent_analyze.py`; the narrative is `ws_invent_results.md`). Counts, signatures and docs only.

## Verdicts

- **INV1: supported**
  - per_order: `{"main": {"adopted": 23, "verified_invention": 335, "verified_control": 259, "attributable": 117}, "shuf": {"adopted": 20, "verified_invention": 306, "verified_control": 246, "attributable": 82}}`
  - note: `"verified_invention = verified at wake plus failed tasks re-solved and verified by the gate or probation (the learner's corpus); at-wake-only counts are in the stream sections"`
  - grows (>=1 adopted and verified > control, every order): `true`
  - reach extended (>=10 attributable, every order): `true`
  - reach_extended: `"yes"`
- **INV2: supported**
  - cells (invention, control) EVAL_B correct at E1071: `{"main|B5000": [19, 11], "main|B20000": [21, 12], "shuf|B5000": [13, 11], "shuf|B20000": [16, 11]}`
  - correct_via_invented: `{"main|B5000": 8, "main|B20000": 8, "shuf|B5000": 5, "shuf|B20000": 5}`
- **INV3: not supported**
  - cells (invention, control) EVAL_C correct at E1071: `{"main|B5000": [7, 11], "main|B20000": [9, 11], "shuf|B5000": [10, 9], "shuf|B20000": [11, 10]}`
  - no harm (not below control by more than 1, every cell): `false`
  - EVAL_C correct via invented (max over budgets): `{"main": 1, "shuf": 1}`
  - transfer beyond experienced concepts (>=1 in every order): `true`
  - transfer_beyond: `"yes"`
- **INV4: supported**
  - second-half attributable solved at wake (share; needs >= 0.5): `{"main": 0.7547169811320755, "shuf": 0.7105263157894737}`
  - router LLM $ per EVAL task at E1071 (invention, control); pooled EVAL_B+EVAL_C: `{"main|B5000": [0.008437678571428572, 0.008651848214285714], "main|B20000": [0.007956276785714285, 0.008528535714285714], "shuf|B5000": [0.009020866071428572, 0.009268294642857142], "shuf|B20000": [0.008754508928571427, 0.008825276785714287]}`
  - wake share part: `true`
  - router spend part (lower in every order and budget): `true`

## Order: main (`inv_main` vs `L1_main`)

- Identical to the control for the first 35 positions; first adoption at E = 32.
- Verified experience tasks: control 259; invention at wake 281, including gate/probation re-solves 335.
- Solved at wake: control 309, invention 336. Selected test-correct at wake: control 246, invention 270.
- Attributable tasks (corpus program calls an invented primitive): **117** (113 test-correct). By how / half: `{"wake": {"first": 23, "second": 40}, "gate": {"first": 29, "second": 11}, "probation": {"first": 12, "second": 2}}`. Second-half wake share: 0.7547.
- Family concentration: 85 families; top family share 0.0342. By concept: `{"InsideOutside": 24, "TopBottom2D": 22, "Center": 16, "AboveBelow": 12, "Copy": 8, "ExtendToBoundary": 8, "ExtractObjects": 7, "CompleteShape": 7, "CleanUp": 6, "Order": 5, "MoveToBoundary": 2}`.
- Flips not attributable to invention: `{"gained_attributable": 94, "gained_not_attributable": 9, "lost": 27, "lost_by_concept": {"CompleteShape": 6, "ExtendToBoundary": 5, "TopBottom2D": 4, "InsideOutside": 4, "Center": 3, "CleanUp": 3, "AboveBelow": 1, "MoveToBoundary": 1}, "gained_not_attr_by_concept": {"AboveBelow": 4, "CompleteShape": 2, "Copy": 1, "ExtractObjects": 1, "MoveToBoundary": 1}, "test_correct_gained_not_attributable": 14, "test_correct_lost": 36}`.
- Model spend: $0.721 total; per adoption 0.0313; per attributable task 0.0062.
- Proposals: `{"n": 132, "calls": 279, "verdicts": {"adopted": 23, "rejected": 91, "probation": 18}, "reasons": {"utility": 109, "teacher:truncated": 10, "dynamic:never_defined": 8, "static:const:long_str": 2, "teacher:bad_signature": 2, "static:const:big_int": 1}, "teacher_fail": {"truncated": 10, "bad_signature": 2}, "seed_fully_matched_turn0": 34, "seed_fully_matched_any_turn": 61, "refusals": 0}`.
- Probation: `{"entered": 25, "adopted_from_probation": 7, "waits_E": [576, 128, 64, 96, 544, 32, 32], "checks": 323, "tasks_checked": 14667, "hits": 7, "check_cpu": 74.236876534, "pool_at_end": 18}`.
- CPU s: `{"wake": 3295.7, "consolidate": 11.0, "sleep": 279.5, "gate_and_probation": 3807.8}`; wall s: `{"segments": 4111.0, "teacher": 2697.5, "invocations": 1}`.

### Adoptions

| name | signature | adopted at E | via | attributable tasks | doc (model) |
|---|---|---|---|---|---|
| n0 | (G, D) -> G | 32 | gate | 5 | Sort multicolour objects by width (descending) and restack them top-down, reusing the input's top-to-bottom gaps. |
| n1 | (G, D, I) -> G | 96 | gate | 4 | Translate every object lying strictly inside another object's bbox by k cells in direction d (clipped to grid). |
| n2 | (G, I, I) -> G | 160 | gate | 2 | Clear interiors of solid rectangles (min side k, interior >=1) that are strictly inside (m=1) or not inside (m=2) another object's bbox. |
| n3 | (G, D) -> G | 192 | probation | 7 | Crop the largest interior object that encloses nothing (cc4) and place it on a blank canvas at the corner/edge given by d. |
| n4 | (G) -> G | 224 | probation | 17 | Keep same-colour 8-connected objects nested inside another's bbox; if none, keep objects enclosing a hole. |
| n5 | (G, C) -> G | 224 | gate | 10 | Paint the centre cell(s) of the whole grid (1 or 2 per axis) with colour c. |
| n6 | (G, I) -> G | 256 | gate | 5 | Paint the k-times scaled bbox (about its centre) of the topmost cc4 object over background cells. |
| n7 | (G, D, I) -> G | 256 | gate | 14 | Erode the object furthest in direction d by k cells on each side (interior only, same colour). |
| n8 | (G, I) -> G | 288 | gate | 3 | Erase same-colour cc4 objects with >=2 cells whose bbox has min side <= k (e.g. straight lines). |
| n9 | (G, D) -> G | 288 | gate | 5 | From each object's bbox centre line, shoot a ray in direction d (object colour) over background to the border. |
| n10 | (G, I) -> G | 320 | gate | 6 | Erode each cc4 object lying entirely above the largest object by k cells on all sides. |
| n11 | (G, D, I) -> G | 384 | probation | 8 | Paint a copy of each multicolour 8-object shifted along d by its extent plus k background cells. |
| n12 | (G, I, I) -> G | 480 | probation | 7 | Shrink solid same-colour cc4 rectangles by k per side (keeping the core); m=1 only those strictly inside another component's bbox, m=2 only those not inside. |
| n13 | (G, C) -> G | 480 | probation | 3 | Paint the full bounding box of the largest cc4 object of colour c with c (repairs noisy solid rectangles). |
| n14 | (G, C, D) -> G | 576 | gate | 2 | Within each cc4 object lying on the side opposite to d (relative to the grid centre), recolour cells at odd path distance from its end nearest -d to colour c. |
| n15 | (G, C) -> G | 608 | gate | 2 | Recolour the odd-offset columns (from its left edge) of the lowest cc4 object with colour c. |
| n16 | (G, D) -> G | 640 | probation | 2 | Slide non-background cells lying strictly inside a hollow object (itself nested in another object) in direction d, stopping at obstacles or the container's inner edge. |
| n17 | (G, D) -> G | 768 | gate | 3 | Largest cc4 object shoots a ray in direction d from its bbox centre line/column (its colour), over background until an obstacle or the border. |
| n18 | (G, C, I) -> G | 800 | gate | 2 | Paint odd-offset rows (1,3,..) of each solid rectangle (min side >= k) strictly inside another object's bbox with colour c. |
| n19 | (G, C, I) -> G | 832 | gate | 2 | Erase cc4 objects of colour c that have exactly k cells (paint background). |
| n20 | (G, I) -> G | 928 | probation | 2 | Pack multicolour 8-objects of size >= k into the bottom-left corner, left to right, bottom-aligned. |
| n21 | (G, C, D) -> G | 992 | gate | 6 | Checkerboard (odd parity from top-left) solid cc4 rectangles that are furthest in direction d. |
| n22 | (G, C, C) -> G | 1024 | gate | 2 | Seeds define a line; cells on the bottom-left side (line included) get a checkerboard: colour a where (r+c) parity matches the seeds, else b. |

### Frozen evaluation (solved / correct; invention vs control)

| cell | invention | via invented (correct / selected) | control |
|---|---|---|---|
| E128|EVAL_B|B5000 | 8 / 5 | 0 / 0 | 7 / 5 |
| E128|EVAL_B|B20000 | 11 / 7 | 1 / 1 | 11 / 8 |
| E128|EVAL_C|B5000 | 10 / 6 | 0 / 0 | 12 / 8 |
| E128|EVAL_C|B20000 | 14 / 9 | 0 / 0 | 14 / 10 |
| E512|EVAL_B|B5000 | 17 / 14 | 6 / 6 | 11 / 9 |
| E512|EVAL_B|B20000 | 21 / 17 | 6 / 6 | 14 / 10 |
| E512|EVAL_C|B5000 | 14 / 10 | 1 / 1 | 14 / 10 |
| E512|EVAL_C|B20000 | 15 / 11 | 1 / 1 | 15 / 10 |
| E1071|EVAL_B|B5000 | 21 / 19 | 8 / 8 | 14 / 11 |
| E1071|EVAL_B|B20000 | 24 / 21 | 8 / 8 | 16 / 12 |
| E1071|EVAL_C|B5000 | 12 / 7 | 1 / 1 | 15 / 11 |
| E1071|EVAL_C|B20000 | 15 / 9 | 1 / 1 | 15 / 11 |

### Router view (pooled EVAL_B + EVAL_C; memoryless LLM answers what the learner does not claim)

| cell | claimed | router correct | LLM $ / task |
|---|---|---|---|
| E128|B5000|invention | 18 | 66 | 0.00992 |
| E128|B5000|control | 19 | 67 | 0.01007 |
| E128|B20000|invention | 25 | 67 | 0.00924 |
| E128|B20000|control | 25 | 69 | 0.00913 |
| E512|B5000|invention | 31 | 70 | 0.00868 |
| E512|B5000|control | 25 | 70 | 0.00898 |
| E512|B20000|invention | 36 | 70 | 0.00826 |
| E512|B20000|control | 29 | 68 | 0.00880 |
| E1071|B5000|invention | 33 | 70 | 0.00844 |
| E1071|B5000|control | 29 | 70 | 0.00865 |
| E1071|B20000|invention | 39 | 70 | 0.00796 |
| E1071|B20000|control | 31 | 69 | 0.00853 |
| memoryless LLM | 0 | 69 | 0.01128 |

## Order: shuf (`inv_shuf` vs `L1_shuf`)

- Identical to the control for the first 114 positions; first adoption at E = 96.
- Verified experience tasks: control 246; invention at wake 260, including gate/probation re-solves 306.
- Solved at wake: control 291, invention 309. Selected test-correct at wake: control 231, invention 245.
- Attributable tasks (corpus program calls an invented primitive): **82** (78 test-correct). By how / half: `{"wake": {"first": 9, "second": 27}, "gate": {"first": 27, "second": 7}, "probation": {"first": 8, "second": 4}}`. Second-half wake share: 0.7105.
- Family concentration: 54 families; top family share 0.0488. By concept: `{"InsideOutside": 20, "TopBottom2D": 17, "AboveBelow": 12, "Center": 11, "CompleteShape": 8, "Copy": 5, "ExtractObjects": 4, "MoveToBoundary": 4, "CleanUp": 1}`.
- Flips not attributable to invention: `{"gained_attributable": 76, "gained_not_attributable": 9, "lost": 25, "lost_by_concept": {"MoveToBoundary": 6, "InsideOutside": 6, "Center": 5, "TopBottom2D": 3, "CompleteShape": 2, "ExtendToBoundary": 1, "AboveBelow": 1, "ExtractObjects": 1}, "gained_not_attr_by_concept": {"AboveBelow": 2, "InsideOutside": 2, "ExtendToBoundary": 2, "CompleteShape": 1, "ExtractObjects": 1, "MoveToBoundary": 1}, "test_correct_gained_not_attributable": 15, "test_correct_lost": 31}`.
- Model spend: $0.769 total; per adoption 0.0385; per attributable task 0.0094.
- Proposals: `{"n": 132, "calls": 285, "verdicts": {"rejected": 99, "probation": 13, "adopted": 20}, "reasons": {"utility": 104, "teacher:truncated": 16, "dynamic:never_defined": 9, "dynamic:slow": 1, "dynamic:identity": 1, "static:const:long_str": 1}, "teacher_fail": {"truncated": 16}, "seed_fully_matched_turn0": 25, "seed_fully_matched_any_turn": 49, "refusals": 0}`.
- Probation: `{"entered": 19, "adopted_from_probation": 6, "waits_E": [416, 416, 544, 384, 96, 32], "checks": 299, "tasks_checked": 12094, "hits": 9, "check_cpu": 83.811785927, "pool_at_end": 13}`.
- CPU s: `{"wake": 2920.2, "consolidate": 7.4, "sleep": 259.3, "gate_and_probation": 2766.5}`; wall s: `{"segments": 3424.3, "teacher": 2867.0, "invocations": 1}`.

### Adoptions

| name | signature | adopted at E | via | attributable tasks | doc (model) |
|---|---|---|---|---|---|
| n0 | (G) -> G | 96 | gate | 11 | Erase the four bounding-box corner cells of the lowest object(s). |
| n1 | (G, I, D) -> G | 128 | gate | 6 | Scale the object most extreme in direction d by k about its centre, painting a solid block of its colour. |
| n2 | (G) -> G | 160 | gate | 8 | Keep non-background cells lying in an object's hole; if none exist, keep only hollow objects. |
| n3 | (G, C) -> G | 256 | gate | 7 | Paint the centre cell(s) of the whole grid (1 or 2 per axis) with colour c. |
| n4 | (G, D, D) -> G | 352 | gate | 4 | Slide each mc8 object to the border along its longer bbox axis: dv if taller, dh if wider. |
| n5 | (G, C) -> G | 384 | gate | 2 | Paint every other row (offsets 1,3,..) of each solid cc4 rectangle (>=3x3) lying strictly inside another object's bbox with colour c. |
| n6 | (G) -> G | 416 | gate | 3 | Keep only the straight line (row, column, diagonal or anti-diagonal) with most non-background cells, filled in its majority colour. |
| n7 | (G) -> G | 448 | gate | 3 | Paint the holes of the smallest hollow object in its own colour; blank elsewhere. |
| n8 | (G, D) -> G | 480 | probation | 5 | Keep the largest cc8 object (ties: lowest), slide it so its bbox sits at the grid edge/corner given by d. |
| n9 | (G, C) -> G | 512 | probation | 2 | Paint a plus of colour c centred on the middle cell of each straight line object (len>=3). |
| n10 | (G, C, C) -> G | 544 | probation | 3 | Blank grid with colour b at background bbox corners of each colour-a object (cc8). |
| n11 | (G, C, D) -> G | 576 | gate | 3 | Among cc4 objects, the one most extreme in direction d gets a top-left-anchored checkerboard of its colour and colour c over its bbox. |
| n12 | (G, D, D) -> G | 640 | probation | 2 | Copy the smallest cc4 object most extreme in d1 and slide the copy along d1 then d2 to the border, leaving the original. |
| n13 | (G, I) -> G | 640 | gate | 3 | Solid cc4 rectangles (both sides >= k) strictly inside another component's bbox lose their four corner cells. |
| n14 | (G, C, C) -> G | 672 | probation | 2 | Checkerboard a/b on the half-plane beyond the object's line (row band, main or anti-diagonal), phased from the first object cell. |
| n15 | (G, D, I) -> G | 704 | gate | 3 | Copy the object most extreme opposite to d, placed beyond it in direction d with a gap of k background cells. |
| n16 | (G, C, D) -> G | 800 | gate | 5 | Find the separator row/column with most non-background cells, then recolour odd-offset cells of cc4 objects lying beyond it in direction d with colour c. |
| n17 | (G, D) -> G | 832 | probation | 6 | Translate each object that neither lies inside nor contains another object's bbox by one step d. |
| n18 | (G, C, D) -> G | 928 | gate | 2 | Checkerboard (own colour / c, phased from top-left) on the solid rectangles most extreme in direction d. |
| n19 | (G, I) -> G | 992 | gate | 3 | Erase bbox corners of solid cc4 rectangles (sides >= k) not strictly inside another non-background component's bbox. |

### Frozen evaluation (solved / correct; invention vs control)

| cell | invention | via invented (correct / selected) | control |
|---|---|---|---|
| E128|EVAL_B|B5000 | 9 / 7 | 1 / 1 | 8 / 6 |
| E128|EVAL_B|B20000 | 11 / 8 | 1 / 1 | 11 / 7 |
| E128|EVAL_C|B5000 | 11 / 8 | 1 / 1 | 9 / 5 |
| E128|EVAL_C|B20000 | 13 / 10 | 1 / 1 | 11 / 7 |
| E512|EVAL_B|B5000 | 14 / 13 | 2 / 2 | 12 / 11 |
| E512|EVAL_B|B20000 | 19 / 14 | 3 / 3 | 13 / 10 |
| E512|EVAL_C|B5000 | 14 / 10 | 1 / 2 | 13 / 9 |
| E512|EVAL_C|B20000 | 14 / 10 | 1 / 2 | 14 / 10 |
| E1071|EVAL_B|B5000 | 14 / 13 | 5 / 5 | 12 / 11 |
| E1071|EVAL_B|B20000 | 18 / 16 | 5 / 5 | 14 / 11 |
| E1071|EVAL_C|B5000 | 14 / 10 | 1 / 2 | 13 / 9 |
| E1071|EVAL_C|B20000 | 15 / 11 | 1 / 2 | 14 / 10 |

### Router view (pooled EVAL_B + EVAL_C; memoryless LLM answers what the learner does not claim)

| cell | claimed | router correct | LLM $ / task |
|---|---|---|---|
| E128|B5000|invention | 20 | 70 | 0.00979 |
| E128|B5000|control | 17 | 69 | 0.00989 |
| E128|B20000|invention | 24 | 71 | 0.00918 |
| E128|B20000|control | 22 | 69 | 0.00953 |
| E512|B5000|invention | 28 | 70 | 0.00888 |
| E512|B5000|control | 25 | 70 | 0.00911 |
| E512|B20000|invention | 33 | 68 | 0.00867 |
| E512|B20000|control | 27 | 69 | 0.00897 |
| E1071|B5000|invention | 28 | 71 | 0.00902 |
| E1071|B5000|control | 25 | 69 | 0.00927 |
| E1071|B20000|invention | 33 | 70 | 0.00875 |
| E1071|B20000|control | 28 | 69 | 0.00883 |
| memoryless LLM | 0 | 69 | 0.01128 |

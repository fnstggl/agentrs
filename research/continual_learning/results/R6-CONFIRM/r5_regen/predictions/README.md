# Frozen Round-3 predictions: machine-readable index (EVAL-P5, Round 5)

`PREDICTIONS_INDEX.json` has 273 entries, one per pre-registered prediction of the Round-3 designs, plus RES-E's dev
hypotheses, so that each can be marked held / refuted / not testable against sealed-seed results. No results were
consulted. Paths are relative to `research/continual_learning/`. Built 2026-12-09, about 00:45 UTC.

**Sources** (frozen files still hash to the R4-audited values: VCEN 99eeaa6b…, REX aa2fd748…, CRISP a915e7ab…, the
last with no freeze hash of its own): VCEN `reviews/R3/SYN-VCEN/PREDICTIONS_FROZEN.md` §5.1–5.15; REX
`reviews/R3/SYN-SIMPLE/PREREG_FROZEN_DESIGN.md` §5 (+ its L3 level row and §7.2 CAM comparison); CRISP
`reviews/R3/SYN-WILD/PREDICTIONS.md` §A + amendment, §B, §C, C-addendum; VMWM `reviews/R3/SYN-MECH/DESIGN.md` §5.1–5.8
(+ §5.7 expected verdicts, §8 kill criteria); RES-E `experiments/RES-E-*/manifest.json` (dev verdicts
`results/RES-E/REPORT.md:56-74`). R4 (ADV-FAIR, ADV-MATH, ADV-EMP, ADV-CAM) is quoted only where it classifies a prediction.

**Conventions.** `statement`/`refutation` are verbatim (markdown, `\|`, ASCII `>=` kept; multi-line items joined with
single spaces); a check confirmed each statement starts at its `source` line and each refutation occurs in its source.
Made-up ids (`VCEN-5.15-k`, `REX-5-k`, `REX-7.2-k`, `VMWM-5.7-<level>`, `VMWM-8-k`, `RES-E-EVALX-1`) say so in `notes`.
`kind` is my classification; R4's view is in `r4_classification` (file:line). Added field `screening_testable`: `yes`
(family/preset and arm in the R5 screening set), `partial` (some clauses), `proxy-only` (design not built; only a
stand-in: RES-E mech for VMWM/MECH, CRISP-lite for CRISP W2–W4 and its prototypes), `no`. Seeds: VCEN and VMWM
pre-register 5 sealed seeds; REX ≥ 10 at B\* = 1 MiB (PREREG:308-322), so REX seed-count rows ("2 of 10", "8 of 10")
cannot be settled at screening.

## Counts per design × kind
| design | total | claim | own-failure | about-other | control/bound | null (unbuilt rung) | conditional |
|---|---|---|---|---|---|---|---|
| VCEN | 86 | 57 | 13 | 0 | 4 | 12 | 0 |
| REX | 53 | 34 | 14 | 2 | 2 | 1 | 0 |
| CRISP | 41 | 34 | 4 | 1 | 1 | 0 | 1 |
| VMWM | 73 | 70 | 1 | 0 | 2 | 0 | 0 |
| RES-E-MECH | 20 | 15 | 2 | 0 | 2 | 0 | 1 |
| all | 273 | 210 | 34 | 3 | 11 | 13 | 2 |

## Counts per design × family × kind
Codes: C claim, F own-failure, A about-other, K control/bound, N null (unbuilt rung), Q conditional. An entry naming
several families counts under each; "other" = non-E-B settings and all-family entries.
- VCEN: B1 C8 | B2 C2F3 | B3 C7F2N4 | B4 C9F2K2N2 | B5 C6F1K2N1 | B6 C8K1N2 | B7 C7N4 | B8 C7F1N3 | B9 C7F2N2 | B10 C6 | B11 C5 | B12 C2F4 | other N1
- REX: B1 C5 | B2 F1K1 | B3 C8F1 | B4 A1C4F2 | B5 C2F3K1 | B6 C4F1 | B7 A1C2F1 | B8 C7F3 | B9 C1F2 | B10 C3 | B11 C1 | B12 C1F3 | other C4N1
- CRISP: B1 C1 | B2 F1 | B3 C11 | B4 K1Q1 | B5 F1 | B6 F1 | B7 A1C17F1 | B8 C4 | B9 C1 | B10 C1 | B11 C1 | B12 C1 | other C1
- VMWM: B1 C1 | B2 C1 | B3 F1 | B4 C11K1 | B5 C6K1 | B6 C9 | B7 C2 | B8 C5 | B9 C10 | B10 C18 | B11 C3 | B12 C2 | other C10
- RES-E-MECH: B4 C2F1K2 | B6 C4 | B9 C3F1 | B10 C3Q1 | other C3

**Families touched.** VCEN, REX, CRISP and VMWM all touch E-B1–E-B12. Beyond that: REX also CAM-REHAB (§7.2); CRISP
"all regression families" (BC.1); VMWM CD-SUITE, the R2-ROUTE construction and clr.worlds scaling. RES-E-MECH: E-B4,
E-B6, E-B9, E-B10 and the synthetic CAL scenarios.
**Screening testability** (yes / partial / proxy-only / no): VCEN 16/24/0/46; REX 18/13/1/21; CRISP 0/1/35/5;
VMWM 0/0/28/45; RES-E 8/2/0/10.

## Testable ONLY outside the screening set (`screening_testable` = "no"), by reason
- **Unbuilt rungs or variants:** VCEN V2–V6 (P3.4, P3.7, P4.5, P6.6, P7.2–P7.6, P8.5, P8.6, P9.6, P10.2, NW1–4, NW2b,
  NW7); REX protected set P and ablations (P3e, PX2, PX3); CRISP W1 and W3 (A7.5, B7.2); VMWM ablations (P-B7-2, P-B10-P).
- **Arms missing from R5:** ICL (P1.5), H1 (P2.4, P8.7), H3 (P3.6, P5.6), X1 (P7.6), X3-online (P4.9, P9.5, H-EB6-3),
  B-RP-L (P4.8, P12.3, F2), exact-protection arms (REX P3d), VCEN V3/V4 (REX P7c), B-MLP-H (VMWM-8-2).
- **E-B2:** P2.1–P2.4, P12.4; REX P2a, P2b, P12d; CRISP B2.1; P-B2-1.
- **E-B10:** P10.1–4; REX P10a–c; CRISP B10.1; all P-B10-*; H-EB10-1–4; VMWM-8-5.
- **Presets outside screening:** E-B1 hard_noise (P1.4); E-B5 observable/noisy/missing (P5.1–5.3, P5.7; REX P5a, P5b,
  P5f; P-B5-1–3); E-B6 sparse/long/cued (P6.4, P6.5; P-B6-6, P-B6-7; H-EB6-4); E-B4 hard_cue (P-B4-8); E-B8
  h100/h10000 (P8.2; REX P8b, P8d; CRISP B8.2; VMWM-8-4); E-B12 long/capacity (P8.4, P12.5; REX P12c); E-B9
  observational and M = 8 (P-B9-O, P-B9-7).
- **No proxy run:** RES-E mech is not scheduled on E-B1/3/7/8/12, so P-B1-1, P-B3-1, P-B7-1, P-B8-1, P-B8-2, P-B12-1
  and VMWM-8-6 have no stand-in.
- **Non-E-B settings:** P-CD-1–6, P-S-1, P-R-1, VMWM-8-1; H-CAL1–3, RES-E-EVALX-1; REX-7.2-1–4. VMWM-5.7-1 is
  untestable because the proxy has no integrity manifest.

## Ambiguities left open (details in each entry's `notes`)
1. **Which VCEN arm scores each row.** Some arm cells omit declared vs schema-free (P1.2, P6.x, P7.1, P9.2–P9.4). Rows
   on E-B2/E-B3/E-B4 name no preset; calib is assumed. The R5 manifest must fix the arm per row.
2. **REX readings.** P12a: point-mean or interval reading (ADV-FAIR). P1c: which learner is "the exact analytic
   learner". P8e, P9b: what "fresh" means. P6d: whether "calib, long" means both presets or the long preset only.
3. **CRISP readings.** A7.4-banded/-sealed are taken to keep A7.4's phase2 ≥ 0.70 ("nothing else changes"). The §B
   decision rule (mean vs CI, number of seeds) is not stated. CRISP-lite is not W2–W4, so every §B row is proxy-only.
4. **VMWM.** Only testable through RES-E mech, whose savings definition differs and which has versions, not templates.
   Whether "< x" applies to the mean or a CI bound is unstated (ADV-MATH). P-CD rows have no refutation column.
5. **RES-E.** The dev "mech-generic" arm still used the public cue-block split; the R5 layout=None arm may differ.
   H-EB4-3 and H-EB9-3 have no refutation clause. No sealed-seed rule was registered (manifests use 3-dev-seed means).
6. **R4 in flux; screening details.** ADV-EMP_on_REX/CRISP.md were edited during indexing (CRISP still has a
   POOL_VERDICT placeholder); line refs as of ~00:45 UTC. E-B11 screening presets unconfirmed; E-B12 screening uses a
   longer E-B4 stream, so calibration numbers in VCEN P12.1 / REX P12a are context only.
7. **Not indexed:** VCEN §5.15 rung table; REX L4/L5/L7 rows and win/lose summary; VMWM L6 row; CRISP DESIGN §5.

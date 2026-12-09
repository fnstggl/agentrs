# ADV-FAIR progress (Round 4, session 2; CPU 52, 1 thread)

- [x] read preamble, README, DIRECTIVE §25-29, RECOVERY, STATUS, SCHEMA, R4 BRIEF
- [x] hash checks: both frozen files match their stated sha256; each file is in exactly one commit (the same commit as
      the design + checks), so git gives no independent timestamp for the freeze (checks/ADV-FAIR_on_*_prereg.*)
- [x] read VCEN design + predictions; REX design + prereg + checks
- [x] REX post-freeze dev numbers re-aggregated from out_b raw files: all match except two label slips
      (checks/ADV-FAIR_on_REX_devnumbers.*)
- [x] REX accounting A-D (checks/ADV-FAIR_on_REX_accounting*.{py,out}, dir ADV-FAIR_on_REX_accounting/)
- [x] discounted-ridge E-B6 baseline (checks/ADV-FAIR_on_REX_discount_eb6.*)
- [x] VCEN declared-structure static ridges on E-B3/E-B4/E-B8 h1000 (checks/ADV-FAIR_on_VCEN_declared_static.*);
      VCEN byte formula at E-B12 budgets (checks/ADV-FAIR_on_VCEN_bytes.*)
- [x] ADV-FAIR_on_REX.md written
- [x] ADV-FAIR_on_VCEN.md, ADV-FAIR_KB_ENTRIES.md written. DONE.

Running: nothing. Status: DONE. CPU used ≈ 25 CPU-min in total (largest single check: E-B8 static ridges ≈ 12 min).

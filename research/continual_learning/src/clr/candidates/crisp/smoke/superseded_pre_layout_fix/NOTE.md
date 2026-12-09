Superseded smoke cells (dev seed 0), run before the C-order fix of 2026-12-09 ~01:20 UTC (learner.py `_solve`,
blocks.py `rowdot`). The evaluator's kill-and-restart check on eb3-calib-crisp-design-concat found digest_equal = True
but outputs NOT bitwise (k = 2: scipy's solve_triangular returns Fortran-ordered weights, a reloaded state is
C-ordered, and the row-wise reduction rounds differently on the two layouts). E-B7 cells (k = 1) were not affected by
the layout but are re-run with the fixed code for consistency. Kept as the record of the defect; not results.

# Seeker prefix rates

From the evidence root use `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m joints.review.curve_check`. The reader uses the same independent [selection and application routines](final_readback.md). This review took about 11 single-thread CPU seconds.

All 1,120 observations of program quality were recomputed from the recorded paid prefixes. Each winner is checked against the independent finite posterior and projection rule, then the graph is interpreted for both calibration and goals. The 16 and 32 rows reuse the actual cold decisions and recorded costs. At 32, 42 of 160 programs differ in bytes from the graph held at 16. Every quality, gain, threshold count, first-crossing list, censor count and action total in the summary agrees. Peak grade discrepancy is below 2.23e−16.

With no measurements the display sign remains fair. Integrating the two sign choices for each rate pair gives both predicted probabilities exactly 0.5, for any binary graph. Thus Q equals one minus the mean squared distance of the 256 displayed prices from 0.5. It ranges from .7975 to .9375 across installations and is independent of the practice arm within each installation. No case meets .97 at zero.

K is the first recorded checkpoint reaching .97 on the grid 0, 1, 2, 4, 8, 16, 32. It uses the held evaluation and is unavailable as an online stopping rule. Of 160 paired method–case trajectories, 15 never reach .97 on the grid and use the 32-order action bill. Another 21 cross and later fall below .97. For Live, Mesh passes on five of eight groups at 16 and all eight at 32. Stop passes on zero and four, respectively. These counts share cases and purchased evidence across arms.

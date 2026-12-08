## 10. Citations (fetched and checked this round by an H1 sub-agent; arXiv/proceedings/Crossref pages)

| key | reference | used for | status |
|---|---|---|---|
| ghashami2016fd | M. Ghashami, E. Liberty, J. M. Phillips, D. P. Woodruff, "Frequent Directions: Simple and Deterministic Matrix Sketching", SIAM J. Computing 45(5):1762-1792, 2016, doi 10.1137/15M1009718, arXiv 1501.01711 | FD guarantee 0 <= A^T A - B^T B, \|\|A^T A - B^T B\|\|_2 <= \|\|A - A_k\|\|_F^2/(ell-k) (paper body Thm 1.1; the abstract states only the spectral bound) | verified |
| liberty2013fd | E. Liberty, "Simple and Deterministic Matrix Sketching", KDD 2013, doi 10.1145/2487575.2487623, arXiv 1206.0594 | FD algorithm | verified |
| rahimi2007rff | A. Rahimi, B. Recht, "Random Features for Large-Scale Kernel Machines", NIPS 2007 | RFF -> Gaussian kernel (T8) | verified |
| rudi2017rf | A. Rudi, L. Rosasco, "Generalization Properties of Learning with Random Features", NIPS 2017, arXiv 1602.04474 | O(sqrt(n) log n) features suffice for O(1/sqrt(n)) bounds (abstract) | verified |
| williams2000nystrom | C. K. I. Williams, M. Seeger, "Using the Nystrom Method to Speed Up Kernel Machines", NIPS 2000 | low-rank alternative (not run) | verified |
| zhuang2022acil | H. Zhuang, Z. Weng, H. Wei et al., "ACIL: Analytic Class-Incremental Learning with Absolute Memorization and Privacy Protection", NeurIPS 2022, arXiv 2205.14922 | prior analytic (recursive least squares) CIL | verified (bibliographic only) |
| mcdonnell2023ranpac | M. D. McDonnell, D. Gong, A. Parveneh et al., "RanPAC: Random Projections and Pre-trained Models for Continual Learning", NeurIPS 2023, arXiv 2307.02251 | random projection to M = 10,000 dims + analytic head (paper body Sec. 5) | verified |
| peng2023icl | L. Peng, P. V. Giampouras, R. Vidal, "The Ideal Continual Learner: An Agent That Never Forgets", ICML 2023, arXiv 2305.00316 | context | verified (bibliographic only) |
| lample2019pkm | G. Lample, A. Sablayrolles, M. Ranzato et al., "Large Memory Layers with Product Keys", NeurIPS 2019, arXiv 1907.05242 | sparse addressing context | verified (bibliographic only) |
| berges2025memory | V.-P. Berges, B. Oguz, D. Haziza et al., "Memory Layers at Scale", ICML 2025, PMLR 267:3831-3842, arXiv 2412.09764 | context | verified (bibliographic only) |
| zeng2019owm | G. Zeng, Y. Chen, B. Cui, S. Yu, "Continual learning of context-dependent processing in neural networks", Nature Machine Intelligence 1(8):364-372, 2019, doi 10.1038/s42256-019-0080-x | OWM (orthogonal weights modification); T4(iii) is its exact-ridge analogue | verified (bibliographic only) |
| kanerva1988sdm | P. Kanerva, "Sparse Distributed Memory", MIT Press, 1988 | SDM-like Hebbian baseline (DiagWTA) | verified (catalogue record) |
| dasgupta2017fly | S. Dasgupta, C. F. Stevens, S. Navlakha, "A neural algorithm for a fundamental computing problem", Science 358(6364):793-796, 2017 | sparse expansion + winner-take-all (WTA mechanism NOT confirmed from fetched pages: could not verify) | partially verified |
| cover1965 | T. M. Cover, "Geometrical and Statistical Properties of Systems of Linear Inequalities...", IEEE Trans. Electronic Computers EC-14(3):326-334, 1965 | capacity of linear threshold units: statement could not be verified from a fetched page; NOT used | could not verify the statement |

No other paper is cited; the directive's other items (Toy Models of Superposition, Superposition of Many Models,
HDC/VSA, TPR, Modern Hopfield, SAE, MDL, Titans/Hope) were not looked up by H1 this round (other teams' scope).

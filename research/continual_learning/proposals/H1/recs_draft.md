## 8. What H1 recommends carrying forward (and what not)

1. **Do not pursue "dense high-D random features + exact ridge" as a fixed-size memory.** Its exact state is
   Theta(min(N d, D^2)) (T2); at D = 65,536 the primal statistic alone is 34 GB. Below that, it is a replay buffer
   with a closed-form solver (the dual), which is fine but not a new memory principle.
2. **Exact analytic memory is worth keeping as a *component*,** in the storage-optimal hybrid form (raw data while
   cheaper, statistic afterwards), wherever the target is a quadratic objective over fixed or slowly-frozen features:
   it is order/boundary-free, joint-optimal, bit-reproducible across restarts (E6), O(D^2) or O(b^2) per update
   independent of history length.
3. **For protection, use structured co-activation:** a fixed router + independent exact blocks (+ optional shared
   global block). It is the only mechanism in this study with a "forgetting impossible" guarantee (bit-exact, T7, E9),
   its exact state is linear in D (D(b+1)/2), and capacity grows linearly with D (0.73-0.86 D; 0.9 D with a global
   block). The price: (i) zero plasticity in protected cells, (ii) the router must be frozen (a learned router breaks
   exactness unless raw data are kept), (iii) fragmentation on generalisation tasks (E4/E5), (iv) a global block
   re-couples everything and loses the bitwise guarantee.
4. **Structure beats dimension for generalisation:** on the compositional stream, a tensor-product feature map that
   binds input features to the task descriptor (D ~ 4.6k) beats unstructured random features at every D tested,
   including the D = infinity kernel limit, and beats the trained MLP + full replay (+0.068 ± 0.030 held-out R^2, E4). D is an approximation parameter converging to a kernel limit (T8); the
   inductive bias of the feature map, not its size, decides unseen-combination generalisation.
5. **Report capacity in facts per persistent byte and per trainable parameter**, not in D: dense exact 16.4 kB/fact
   (D = 4,096, packed), routed ~1.2 kB/fact (b = 256, packed), raw replay 0.52 kB/fact for d = 64 facts. For pure memorisation an
   exact analytic memory is *less* storage-efficient than storing the facts.

## 9. Limitations and what H1 could not do this round

- CPU only, shared lane (~17 agents on 16 logical CPUs): every process got 20-45% of a core; the comp-stream dense
  runs at D = 65,536 therefore use checkpoint evaluation only (no per-task diagonal), and only one router family (orthogonal
  LSH) and one block size per generalisation run were tried.
- Inputs are synthetic (Gaussian facts, random-MLP compositional mechanisms, Gaussian class mixtures, sklearn digits);
  no learned embeddings (CAM keys) were used, so the effect of low intrinsic dimension of real keys on numerical
  rank (capacity << D) is only partially probed (E2 with d = 8 keys, if completed).
- Not implemented: Nystrom / low-rank + diagonal, banded / chordal co-activation structures (T2 covers them only via
  the upper bound), hashed covariances (classified as approximate without a bound), learned routers.
- The storage lower bound (T2) is proven for V = Sym(D) or inverse-closed V; the general sparse-pattern case is open.
- Statistical retention claims stop at ~10^5-10^7 checks; 12-nines statements rest on the structural argument (T7),
  whose assumptions (deterministic floating point, canonical query path, no hardware faults) are not themselves tested
  beyond this machine and build.
- MLP + replay was given a single architecture (2 x 256, Adam) with a 4-point tuning grid; a stronger trained baseline
  might narrow or reverse gaps.

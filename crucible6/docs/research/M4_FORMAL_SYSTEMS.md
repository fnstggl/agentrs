# M4 formal systems survey: which proof kernel for Crucible 6 (E8, L9)

Architect's research note for INTERFACE_CONTRACTS_v4 DRAFT section 5 (2026-12-06). It extends
EXTERNAL_IMPLEMENTATIONS.md §8, which pinned Lean 4 and Metamath versions and ran mmverify.py on the Metamath
book's `demo0.mm`. Facts marked *(measured)* were produced on this host for this note. Everything else is cited.

## 1. Requirements (MASTER_SPEC §11, §19 E8/L9, §20)

| # | Requirement | Why |
|---|---|---|
| R1 | **Minimal trusted kernel.** Its size should be small enough to audit, and ideally to differential-test against independent checkers. | MS 11: "an isolated formal system with a minimal trusted verification kernel" |
| R2 | **Axioms are data and fully auditable.** Every accepted theorem has an exact axiom dependency set. No submission can add axioms. | E8: reject "invalid or circular evidence"; smuggled axioms |
| R3 | **Determinism with explicit integer resource bounds.** The verdict is ACCEPT, REJECT or UNKNOWN, identical on every machine. | MS 4 (no host timing in results); MS 11 ("explicit resource bounds and may return unknown") |
| R4 | **No library in the strict track.** Only declared initial rules. Generated foundations must be possible. | MS 11: "exclude existing theorem libraries ... expose only the declared initial formal rules" |
| R5 | **Isolation.** The checker runs evaluator- or simulator-side and never executes learner code. It has no network and is cheap per check. | MS 9, 20; ISOLATION_DESIGN 2 |
| R6 | **A learner-friendly action space.** Proof steps should be small discrete choices. | Track A learners act through discrete heads |

## 2. Systems surveyed

| System | Trusted core | Axioms / foundation | Determinism, bounds | Independent checkers | Fit |
|---|---|---|---|---|---|
| **Metamath** | The whole check is substitution plus a stack machine over RPN label sequences, with disjoint-variable checks. The language is specified in about one book chapter [MM-book]. mmverify.py is **708 lines** of Python *(measured; commit 63a2aa3)*. | The logic is entirely data (`$a` statements in a `.mm` database). No built-in logic. | Fully deterministic. There are no built-in resource bounds, but each step is a bounded symbol operation, so integer budgets are easy to add. | "Over a dozen" (C, Rust, Python, Haskell, Julia, ...) [MM-home]; metamath-knife (Rust) [MM-knife]; checkmm.cpp [MM-jl] | **Best fit for R1-R4, R6** |
| **Metamath Zero (MM0)** | A Metamath-derived multi-sorted first-order logic with a binary proof format. Its design aims at a verifier that can verify its own binary, and it reports checking all of set.mm in under 200 ms [MM0]. | Data (`.mm0` specification + `.mmb` proof). | Deterministic; near-linear checking. | Carneiro's verifier; it is a research system. | A good upgrade path once Crucible's kernel needs speed; more machinery than needed now |
| **HOL Light** | An LCF kernel of about **400-430 lines of OCaml** [HOLL-self; Kepler-arXiv]. Candle is a verified clone with an end-to-end correctness theorem down to machine code [Candle]. | Fixed HOL plus 3 mathematical axioms. New axioms are possible via `new_axiom` (auditable via `axioms()`). | Deterministic logic. Checking runs inside an OCaml toplevel; there is no exported step budget. | Candle (verified); HOL Zero (not reviewed) | Small, but proofs are OCaml programs (tactics). Running learner-chosen OCaml breaks R5, and the foundation is fixed HOL, not generated (R4) |
| **Lean 4** | The kernel checks a dependent type theory. Proofs are produced by a large elaborator/tactic framework outside the kernel. | Four standard axioms: `propext`, `Classical.choice`, `Quot.sound`, plus `sorryAx` [Lean-axioms]. `axiom` adds unchecked axioms; `#print axioms` lists a declaration's transitive axioms [Lean-axioms]. | We found no documented deterministic step budget for kernel checking. `maxHeartbeats` bounds the elaborator (EXTERNAL_IMPLEMENTATIONS §8). | External kernels: nanoda (Rust), lean4lean (Lean, partly verified), con-leche (Lean, with a machine-checked proof that every accepted environment has a set-theoretic model) and con-ron (Rust port), all fed by an NDJSON export format v3.1.0 [Lean-ext; Lean4Lean] | Excellent assurance (several independent kernels), but a huge toolchain, `Init` loaded by default (R4), and no exact budgets (R3). **Optional export target for enriched tracks (Track C)** |
| **Coq / Rocq** | Kernel of about **20k lines of OCaml plus about 10k lines of C** for the conversion VM [MetaCoq-tour]. A 2019 figure is 18k of about 200k lines [Coq-ws19]. MetaCoq has a checker proven sound and complete, without modules, template polymorphism or eta [MetaCoq-JACM]. | CIC plus optional axioms (auditable with `Print Assumptions`, not verified here). | No step budget documented here. | MetaCoq's verified checker; `coqchk` (not reviewed) | Large TCB; same R3/R4 problems as Lean |
| **Mizar** | A checker pipeline (Accommodator, Verifier, Exporter) [Mizar-sys]. It is classified as having **no small proof kernel** [Survey-1912; Wiedijk-FOM]. | Tarski-Grothendieck set theory plus the Mizar Mathematical Library. | Not designed for budgets. | Independent certification work exists (Kaliszyk-Pąk, in Isabelle; not reviewed) | Unsuitable (R1, R4) |

Classifications differ between sources: a 2019 survey lists Coq as satisfying the de Bruijn criterion, while
Wiedijk argues that only the HOL systems have truly small kernels [Survey-1912; Wiedijk-FOM]. We use measured or
published sizes, not labels.

## 3. Probe: what an unmodified Metamath verifier does with adversarial submissions *(measured)*

Setup: mmverify.py @63a2aa3 (github.com/david-a-wheeler/mmverify.py), run with `python3 -I` on CPUs 88-95. The
databases are variants of `demo0.mm` (Metamath book, public domain):

| Variant | What it adds to demo0 | Verdict |
|---|---|---|
| valid | the book's theorem `th1 \|- t = t` with its proof | ACCEPTED |
| invalid | the same proof attached to `bad \|- t = r` | REJECTED: "Stack entry `\|- t = t` does not match proved assertion `\|- t = r`" |
| circular | `th2 $p \|- t = t $= th2 $.` (cites itself) | REJECTED: "No statement information found for label th2" |
| forward | `th0`'s proof cites `th1`, which is stated later | REJECTED: "No statement information found for label th1" |
| **smuggled** | `axcheat $a \|- t = r $.` followed by `th3 $p \|- t = r $= tt tr axcheat $.` | **ACCEPTED** |

Consequences for the Crucible kernel (contract v4 5.3):
1. Metamath's declare-before-use rule rejects circular and forward evidence by construction, provided the
   registry of accepted theorems is append-only and ordered.
2. The kernel alone cannot detect axiom injection. An `$a` is as legitimate as any other statement in a database
   the submitter can write. Smuggling must therefore be impossible by **format**: a submission carries only a
   statement and a proof (label sequence), never declarations. The database is pinned by hash and computed
   dependency closures are audited (the T4 tests of contract v4 5.6).

## 4. Recommendation (adopted into the v4 DRAFT, section 5)

1. **Kernel.** An in-house **Metamath-subset kernel** `crucible6.formal.kernel`. Proofs are uncompressed label
   sequences. It handles floating/essential hypotheses, `$d` checks and typecodes, with integer budgets on proof
   length, stack depth, expression length and substitution work. Verdicts are ACCEPT, REJECT(reason) and
   UNKNOWN(budget). The target size is ≤ 500 lines of numpy-free Python. It is pure, deterministic, and runs in
   the simulator/evaluator only.
2. **Differential testing** against mmverify.py (MIT) and metamath-knife (MIT/Apache-2.0) on generated
   foundations, mutated proofs and `set.mm` subsets (stress only; never given to agents).
3. **Foundations are generated data** (contract v4 5.2): the strict track uses a declared minimal logic plus
   per-world generated axiom systems. Enriched tracks may load larger libraries and are labelled.
4. **Lean 4 is optional, for export and cross-check only** (Track C / enriched math). An accepted theorem of a
   foundation that Lean can encode may be exported and re-checked by `lean` plus an external kernel (nanoda or
   lean4lean). This is never on the acceptance path.
5. **Upgrade path.** If checking cost matters at scale, MM0's binary format and verifier design [MM0] are the
   reference.

## References (URLs accessed 2026-12-06)
* [MM-book] N. Megill, D. A. Wheeler, *Metamath: A Computer Language for Mathematical Proofs*, 2019 (public
  domain; Lulu ISBN 9780359702237). https://us.metamath.org/downloads/metamath.pdf
* [MM-home] Metamath home page (verifier list; "over a dozen" verifiers). https://us.metamath.org/
* [MM-knife] metamath-knife (Rust). https://github.com/metamath/metamath-knife
* [mmverify] mmverify.py. https://github.com/david-a-wheeler/mmverify.py (also https://github.com/io12/mmverify.py)
* [MM-jl] metamath.jl (inspired by checkmm.cpp; 2016 set.mm timings). https://github.com/stjordanis/metamath.jl
* [MM0] M. Carneiro, *Metamath Zero: The Cartesian Theorem Prover*, arXiv:1910.10703 (2019-2020).
  https://arxiv.org/abs/1910.10703
* [HOLL-self] J. Harrison, *Towards self-verification of HOL Light* (IJCAR 2006).
  https://www.cl.cam.ac.uk/~jrh13/papers/holhol.pdf
* [Kepler-arXiv] T. Hales et al., *A formal proof of the Kepler conjecture*, arXiv:1501.02155.
  https://arxiv.org/abs/1501.02155 ; and *Mathematics in the Age of the Turing Machine*, arXiv:1302.2898
  (kernel "430 lines"). https://arxiv.org/abs/1302.2898
* [Candle] O. Abrahamsson, M. O. Myreen, R. Kumar, T. Sewell, *Candle: A Verified Implementation of HOL Light*,
  ITP 2022, LIPIcs 237, 3:1-3:17. https://doi.org/10.4230/LIPIcs.ITP.2022.3
* [Lean-axioms] Lean Language Reference, "Axioms". https://lean-lang.org/doc/reference/latest/Axioms/
* [Lean-ext] Lean Language Reference (4.37.0-rc2), "External Kernels" (nanoda, lean4lean, con-leche, con-ron;
  export format 3.1.0). https://lean-lang.org/doc/reference/4.37.0-rc2/External-Kernels/
* [Lean4Lean] M. Carneiro, *Lean4Lean: Verifying a Typechecker for Lean, in Lean*, arXiv:2403.14064.
  https://arxiv.org/abs/2403.14064 ; nanoda: https://github.com/ammkrn/nanoda_lib
* [MetaCoq-tour] M. Sozeau et al., *Touring the MetaCoq Project (Invited Paper)*, arXiv:2107.07670.
  https://arxiv.org/abs/2107.07670
* [MetaCoq-JACM] *Correct and Complete Type Checking and Certified Erasure for Coq, in Coq* (JACM 2024);
  *Coq Coq Correct!* (POPL 2020). https://rocq-prover.org/papers
* [Coq-ws19] Coq Workshop 2019 slides (kernel ≈ 18,000 of ≈ 200,000 lines).
  https://ps.uni-saarland.de/~forster/downloads/slides-coqws19.pdf
* [Mizar-sys] Mizar System. https://mizar.uwb.edu.pl/system/
* [Survey-1912] *A Survey on Theorem Provers in Formal Methods*, arXiv:1912.03028. https://arxiv.org/abs/1912.03028
* [Wiedijk-FOM] F. Wiedijk, FOM mailing list, October 2014. https://cs.nyu.edu/pipermail/fom/2014-October/018277.html

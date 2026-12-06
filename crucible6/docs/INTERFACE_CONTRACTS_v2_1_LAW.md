# Crucible 6.0 interface contracts v2.1: the law-expression language (amendment for ruling L15)

Status: specified by workstream D2 (branch c6/d2) on 2026-12-06, before the implementation was committed. It implements
lead ruling **L15** of INTERFACE_CONTRACTS_v2.md (MASTER_SPEC Part 6; review finding C6-E6-1 / M1_REVIEW R-E6-1) and
is binding for `gen` (workstream CD), `ref` (CD) and `jaxb` (M) once the lead adopts it. Everything not restated here
is v2 (and v1.1 where v2 is silent). Code-level source of truth: `crucible6/src/crucible6/law/`.

**Revision 2** (same day, with the implementation; marked [rev. 2] where it occurs): the batched evaluator is an
unrolled loop, not a `lax.scan` (3.3, measured); a budget-level stack bound `stack_max` (default 8) defines the
machine's slot count M and is part of validity (3.2, 3.3, 4.4, 5) - it removes an XLA fusion cliff at L = 32 and
changes no default-budget program; the `exact` fingerprint level carries the species role (7.1). The registered E6
sets, seeds and statistic of 7.3 are unchanged, and the E6 report is bit-identical before and after rev. 2.

Section map: 1 where conditions act; 2 types, grammar, integer semantics; 3 bytecode and machine; 4 generator; 5
params and config; 6 interfaces; 7 structural fingerprint and the registered E6 statistic; 8 cost; 9 integration
notes; 10 calibration record.

## 1. Where conditions act

### 1.1 Toggle and reduction
* `M2Config` gains `law_conditions: bool = True` [CORE] and `law: LawBudget = LawBudget()` (section 5). Both are part
  of world identity (spec hash).
* With `law_conditions = False` every condition is the **empty program** (all NOP words), which evaluates to 1 (true)
  in every cell, so every reaction behaves exactly as in v2 without L15. The reduction property of v2 section 0 is
  therefore preserved: all toggles off, including `law_conditions`, reproduces v1 bit for bit. The condition draws
  live in their own counter space (4.1), so turning conditions on or off changes no other param.
* v1 worlds (`m2 = None`) have no conditions and no `rx_cond` param.

### 1.2 The gate (v2 step 5.4, spontaneous reactions)
At the start of step 5.4 (after the excitation update 5.3) build the field array `fields = law.cell_fields(heat, e',
deg, matter)` from the **current working state** (heat after 5.3, the post-5.3 excitation `e'`, matter after 5.2,
bond degree from `cell_bond`) and evaluate every condition once on every cell:

```
cond[r, c] = law.eval(rx_cond[r], fields)[c] != 0          # snapshot, for all r in 0..R-1 and all cells c
```

The reaction loop is unchanged except that reaction r fires in cell c only if **every v1/v2 test passes (reactants,
catalyst, activation with the working heat incl. the 3.7 excitation drop, `heat + delta_e >= 0`) AND `cond[r, c]`**.
Conditions are not re-evaluated after earlier reactions of the same tick (snapshot semantics). ROCK cells never
react, as before.

*Rationale:* one batched evaluation per tick (R programs x cells) instead of R sequentially dependent ones; no
dependence on cell or reaction iteration order; identical on both backends; and a neighbour-sum read is well defined
(it reads the neighbours' pre-reaction state). The activation test keeps using the working heat as in v1.

### 1.3 What conditions do not touch
* **Agent REACT ignores conditions** (as it ignores activation; L15). Agents can therefore run a reaction that the
  local physics forbids, at the agent's energy cost: a discoverable advantage of embodiment.
* Conditions gate only. They carry no energy and change no state, so the v2 energy and atom invariants (3.9) are
  untouched.
* `rx_cond` is a hidden param: added to `schema.HIDDEN_PARAMS` and `env.public.WITHHELD`. Learners see only the
  consequences (which cells react, visible through matter and heat). `law.pretty` output is evaluator-side only.

## 2. Types, grammar and exact integer semantics

### 2.1 Grammar
Two types: `I` (int32) and `B` (boolean, stored as int32 0 or 1). A condition is a `B` expression.

```
B ::= LT(I, I) | EQ(I, I) | AND(B, B) | OR(B, B) | NOT(B)
I ::= CONST c | READ j | ADD(I, I) | SUB(I, I) | MUL(I, I) | MIN(I, I) | MAX(I, I) | SHR_k(I) | ITE(B, I, I)
```
There are no boolean leaves and no implicit coercion between `I` and `B`. Every boolean is built from a comparison of
integers, so even the smallest condition (`LT(I, I)`, size 3) relates two physical quantities or a quantity and a
constant. Size = number of nodes; depth = number of nodes on the longest root-to-leaf path (a leaf has depth 1).
Budget: depth <= D, size <= S (section 5).

### 2.2 Field reads (`READ j`)
Per cell, with K species, the field vector has `F = 2 (3 + K)` entries (field-major arrays `int32[F, H, W]`):

| j | field |
|---|---|
| 0 | `heat` (cell heat) |
| 1 | `excite` (`cell_excite` after 5.3: 1 excited, 0 rest, -r..-1 refractory; 0 when the excitation layer is off) |
| 2 | `bond` = `deg(c)` of v2 3.1, the sum of the strengths of c's up to four bonds (0 when bonds are off) |
| 3 + k | `matter[k]`, k < K |
| (3 + K) + i | `nsum(field i)`: the sum of field i over the 4 edge neighbours, i < 3 + K |

`nsum(v)(c) = ((v_N + v_E) + v_S) + v_W` with saturating int32 additions (2.3) in exactly this order (N = (y-1, x),
E = (y, x+1), S = (y+1, x), W = (y, x-1)); a neighbour outside the grid contributes 0. ROCK neighbours contribute
their real values (heat is defined on rock; matter, excitation and bonds are 0 there). `deg` is computed as
`((east + south) + west_neighbour.east) + north_neighbour.south`, also saturating. `law.cell_fields(xp, heat,
excite, deg, matter_planes)` and `law.bond_degree(xp, cell_bond)` implement this for numpy and jax.numpy.

"bond count" in L15 is read as `deg` (bond strength sum) because `deg` is already the v2 physical quantity (PUSH
seed, sealing) and equals the edge count when every bond has strength 1.

### 2.3 Integer semantics (identical in numpy and JAX)
Let `sat(v) = min(max(v, -2^31), 2^31 - 1)` applied to the exact integer result.

| op | value |
|---|---|
| `CONST c` | c (generated: `abs(c) < 2^const_bits`; encodable: `abs(c) < 2^26`) |
| `READ j` | field j of the cell |
| `ADD(x, y)`, `SUB(x, y)`, `MUL(x, y)` | `sat(x + y)`, `sat(x - y)`, `sat(x * y)` |
| `MIN(x, y)`, `MAX(x, y)` | as named |
| `SHR_k(x)` | `floor(x / 2^k)` (arithmetic shift), k in [1, 31] (generated: [1, shift_max]) |
| `LT(x, y)`, `EQ(x, y)` | 1 if `x < y` / `x == y`, else 0 |
| `AND(p, q)`, `OR(p, q)`, `NOT(p)` | on truthiness (`!= 0`), result 0 or 1 |
| `ITE(c, x, y)` | x if `c != 0` else y (both branches are evaluated; no side effects exist) |

No division, no modulo, no floating point in the semantics. Reference (numpy): exact int64 arithmetic then `sat`
after every arithmetic node (`|int32 * int32| <= 2^62` is exact in int64). Batched (JAX): pure int32, exact with and
without `jax_enable_x64`: add/sub use the two's-complement overflow test (`((a ^ r) & (b ^ r)) < 0` for `r = a + b`);
mul uses the wrapped int32 product r plus a float32 magnitude bound: if `|float32(a) * float32(b)| > 2^31 + 2^21` the
product certainly overflows; otherwise `|a * b| < 2^32` and it overflows iff r's sign differs from the true sign
(r = 0 with nonzero operands implies `|a * b| >= 2^32`). Saturation goes to `INT32_MIN` when the true sign is
negative, else `INT32_MAX`. The equivalence suite (section 6.3) includes saturation extremes.

## 3. Bytecode and the evaluation machine

### 3.1 Encoding
A program is the **postorder** (postfix) serialisation of the tree: one int32 word per node,

```
word = op + 32 * arg          op = word & 31        arg = word >> 5   (arithmetic shift; arg is signed)
```

| op | name | arg | pops | pushes | types |
|---|---|---|---|---|---|
| 0 | NOP | 0 | 0 | 0 | padding |
| 1 | CONST | c | 0 | 1 | -> I |
| 2 | READ | j | 0 | 1 | -> I |
| 3..7 | ADD SUB MUL MIN MAX | 0 | 2 | 1 | I I -> I |
| 8 | SHR | k | 1 | 1 | I -> I |
| 9, 10 | LT EQ | 0 | 2 | 1 | I I -> B |
| 11, 12 | AND OR | 0 | 2 | 1 | B B -> B |
| 13 | NOT | 0 | 1 | 1 | B -> B |
| 14 | ITE | 0 | 3 | 1 | B I I -> I |
| 15..31 | reserved | | 0 | 0 | behave as NOP on the machine; invalid for the validator |

Operand order: `x y SUB` = x - y, `x y LT` = x < y, `c x y ITE`. Each condition occupies exactly **L = S =
size_max** words: the expression's words first, then NOP padding (0) to L. The all-NOP program is "no condition".

### 3.2 Well-formedness (`law.validate`, `law.decode`)
A program is **valid** iff: the non-NOP words form a prefix; every opcode is 1..14; CONST `abs(arg) < 2^26`, READ
`0 <= arg < F`, SHR `1 <= arg <= 31`, every other opcode `arg = 0`; the typed stack simulation never underflows and
every operand has its signature type; exactly one value remains and it has type B (or nothing remains: the empty
program); [rev. 2] and its maximal stack depth is at most `M = max(3, min(stack_max, (2L + 1) // 3))`. Any
well-formed program of length <= L has at most `(2L + 1) // 3` leaves (each ternary op consumes two more values than it
pushes), hence never a deeper stack, so for L <= 11 (the default L = 8: M = 5) the stack bound excludes nothing.
Measured need of generated programs: <= 4 slots at L = 8, <= 5 at L = 16, <= 6 at L = 32 (stack_max = 8).

**Invalid programs are impossible by construction:** (i) the generator only serialises typed trees (section 4), so
type errors, stack underflow and leftover values cannot be produced; (ii) `gen.admit` re-validates every row of
`rx_cond` against the budget (check (a) well-formed); (iii) `rx_cond` is a hidden immutable param: no action, VM
instruction or learner can write it; (iv) and even so, the machine below is **total**: every int32 word sequence has
one defined result, identical on both backends (tested on random garbage words), so a corrupted param can neither
crash a backend nor make the backends diverge.

### 3.3 The machine (`law.eval_np_machine` = `law.eval_jax`)
Stack of `M = max(3, min(stack_max, (2L + 1) // 3))` [rev. 2] int32 slots per cell, held **top first** (`s0` = top), zero-initialised; a depth
counter `sp = 0` that does not depend on the cell (no data-dependent control flow anywhere). For each of the L words
in order: decode `op, arg`; reserved opcodes become NOP; NOP leaves everything unchanged. Otherwise compute `res`
from `s0, s1, s2` and `arg` (binary ops use `x = s1, y = s0`; ITE uses `c = s2, x = s1, y = s0`; READ clamps j to
`[0, F - 1]`; SHR clamps k to `[0, 31]`), then

```
stack <- [res] + stack[pops:] + [0] * pops      truncated to M slots   (a push into a full stack drops the bottom)
sp    <- min(max(sp - pops, 0) + 1, M)
```

Popping an empty slot reads 0. Result: `s0` if `sp >= 1`, else 1. On valid programs this equals the tree semantics of
2.3 (and none of the clamps or drops ever triggers).

**Batched evaluation:** a fixed-length loop over the L words, **unrolled at trace time** (L is static), vectorised
over every cell (and `vmap`ped over reactions and worlds). Each step computes every opcode's result branch-free and
selects by opcode class; the stack shift is a select among four static slices (pops 0, 1, 2, 3). There are no gathers
on the stack, no `lax.switch`, no int64. [rev. 2] Unrolling replaced the drafted `lax.scan`, which was ~100-250x
slower (at L = 8, 64 worlds x 8 conditions: 3.9 ms vs ~15 us per world-tick): XLA fuses the unrolled program into
one elementwise loop over the cells, whereas a scan (or a scan over unrolled chunks, or optimization barriers between
chunks) writes every stack plane and intermediate to memory at every boundary. Per step the opcode results are
grouped into 9 classes (ADD/SUB share one saturating adder via `x - y = x + ~y + 1`; MIN/MAX one select; the five
boolean opcodes one 4-entry truth-table lookup), which keeps the fused graph below the size at which XLA stops
fusing (without the grouping and the stack bound, L = 32 ran ~50x slower than L = 24). Two exact
static bounds skip dead stack work for any words: before step i only slots 0..i-1 can be nonzero (each step pushes
at most one value), and after step i a slot j > 2 (L - 1 - i) can never reach the top again (each step lifts a value
by at most two slots).

## 4. The generator (`law.generate(cfg, seed, n_reactions) -> int32[n_reactions, L]`)

### 4.1 Randomness
Condition r of world `seed` uses only `rng.hash4(np, seed, tick = 1 + r, STREAM_GEN, index = (PHASE_LAW << 24) + i)`
with `PHASE_LAW = 18` and an explicit counter `i = 0, 1, 2, ...` (< 2^24). Every other generator phase uses tick 0,
so condition draws never collide with them, and condition r depends only on `(seed, r, K, LawBudget, probe bank)`:
adding reactions, changing the chemistry draws or toggling conditions changes no other condition or param.
`gen.draws` reserves phase 18 (and 19 for the probe bank, below). `np.random` is never used.

### 4.2 Size target
`feasible = {n in [3, S] : some B-tree of size n and depth <= D exists}`; draw `t` uniformly from `feasible`
(`below(len(feasible))`). So the expected condition size and nesting grow with the budget (S, D), not with a menu.

### 4.3 Typed tree sampling `sample(T, n, d)`
* `n = 1` (T must be I): a leaf. CONST with probability `p_const_1024 / 1024` (`u32 & 1023 < p`): magnitude class
  `m = below(const_bits + 1)`, `c = below(2^m)` (0 if m = 0), negated with probability `p_neg_1024 / 1024`. Else READ:
  family drawn by `family_weights` over (heat, excite, bond, matter), neighbour sum with probability 1/2, species
  `k = below(K)` for matter.
* `n > 1`: the productions of T in the fixed order I: (ADD, SUB, MUL, MIN, MAX, SHR, ITE), B: (LT, EQ, AND, OR, NOT);
  keep those for which `n - 1` can be split among the operand types with each part an achievable size at depth
  `d - 1`; draw one uniformly; draw a split uniformly from the feasible splits (lexicographic order); SHR draws
  `k = between(1, shift_max)`; recurse into the operands left to right.
Achievable sizes are a finite table per (type, depth, cap), computed exactly.

### 4.4 Degenerate expressions are rejected, never simplified
A drawn tree is checked in this order; the first failing check is the recorded rejection reason:
0. `stack_depth` [rev. 2]: its postorder serialisation needs more than M machine slots (never at L <= 11; not
   observed at all on the registered E6 sets).
1. `const_subtree`: an operator node whose operands are all constants (it folds to a constant).
2. `double_negation`: NOT directly over NOT.
3. `constant_node`: an operator node (any, including the root) whose value is the same on every cell of the probe
   bank (constant folding over realistic inputs: `x - x`, `excite < 7`, `min(matter, -5)`, ...).
4. `passthrough`: an operator node whose value equals one of its operands' values on every bank cell (a no-op clamp
   `min(heat, 4000)`, `x * 1`, an implied conjunct `AND(p, q) == p`, an ITE whose condition is always true).
5. `trivial_root`: the root's true-fraction on the bank lies outside `[q, 1 - q]`, `q = nontrivial_1024 / 1024`.
6. `irrelevant`: some non-root node does not influence the root: replacing its values by its own values rolled by
   `n/2 + 7` or `n/3 + 11` cells (a READ or operator node), or a constant c by `c -/+ (abs(c) // 2 + 1)`, leaves the
   root unchanged on every bank cell (dead code, e.g. a branch that is never selected).

A rejected draw is redrawn at the same size target, up to `max_tries` times; then the target is lowered to the next
feasible size. If every size fails (never observed), the condition is `LT(heat, median bank heat)` and the event is
counted (`fallbacks`). `law.generate_with_info` returns per condition: target, accepted size and depth, attempts,
rejections per reason; and per world the rejection rate (rejected / attempted draws).

**Probe bank** (`law.probe_bank(K, bond_max, refractory)`): a fixed function of K, `bond_max` and the maximum
refractory period, NOT of the world seed (draws: `hash4(np, 0x1A3B2C4D, K * 65536 + bond_max * 256 + refractory,
STREAM_GEN, (19 << 24) + i)`). Eight 16 x 16 grids (2,048 cells), each with a matter density (1/8, 1/4 or 1/2 per
species), a heat level in [0, 384] plus a gradient (0..16 per column) plus noise in [0, 63] plus hot cells (1/32,
+128..511), 1/8 empty cells, 1..12 units of present species, excitation states in [-refractory, 1] on 1/4 of the
matter cells, bonds of strength 1..bond_max on 1/4 of the edges between matter cells; fields and neighbour sums via
`cell_fields`. It is a generator-side screen for degeneracy, not a claim about any world's dynamics; admission
reports the real per-world behaviour (9.1).

## 5. Params layout and config

* **Param** `rx_cond`: int32 `[R, L]`, appended after the v2 reaction params (`rx_ex_drop`), one row per reaction in
  reaction order; the constants live inside the words (no separate constant table). Hidden. Canonical (unpadded)
  params have the world's R rows; the batched layout pads to `R_max` with all-NOP rows (padded reactions never fire
  anyway: `rx_valid`). L is fixed per world by the budget (`L = law.size_max`), so worlds of one config batch
  together.
* **Config** `LawBudget` (frozen dataclass of ints, defined in the dependency-free module `crucible6.law.budget`;
  `config.M2Config` imports it from there):

| field | default | meaning |
|---|---|---|
| `depth_max` | 4 | D |
| `size_max` | 8 | S = bytecode length L |
| `const_bits` | 9 | generated constants `abs(c) < 2^const_bits` (log-uniform magnitude class) |
| `shift_max` | 4 | SHR amounts in [1, shift_max] |
| `p_const_1024` | 256 | P(int leaf is a constant) x 1024 |
| `p_neg_1024` | 128 | P(constant negated) x 1024 |
| `nontrivial_1024` | 32 | q x 1024 for the trivial-root check |
| `max_tries` | 64 | draws per size target |
| `family_weights` | (1, 1, 1, 1) | read-family weights (heat, excite, bond, matter) |
| `stack_max` | 8 | [rev. 2] machine slots `M = max(3, min(stack_max, (2L + 1) // 3))`; part of validity |

The reference out-of-distribution law budget used by E6 is `LawBudget(depth_max=6, size_max=16)` (L = 16).

## 6. Interfaces (`crucible6.law`; depends only on `crucible6.rng`, numpy, and jax lazily)

```python
bc  = law.generate(cfg, seed, n_reactions, budget=None)        # int32[R, L]; budget defaults to cfg.m2.law
bc, info = law.generate_with_info(cfg, seed, n_reactions)       # + rejection statistics (4.4)
law.empty(R, L)                                                 # all-NOP rows (conditions off / padding)
f   = law.cell_fields(xp, heat, excite, deg, matter_planes)     # int32[F, H, W]; matter_planes int32[K, H, W]
deg = law.bond_degree(xp, cell_bond)                            # int32[H, W] from int32[H, W, 2]
law.eval_np(bc, f)          # reference: typed tree evaluation -> int32[R, H, W] (0/1)
law.eval_np_machine(bc, f, stack_max=8)  # the total machine of 3.3 in numpy (any words)
law.eval_jax(bc, f, stack_max=8)         # batched machine; jit/vmap; bc int32[..., L], f int32[F, *cells];
                                         # stack_max is static: pass the world's LawBudget.stack_max
law.validate(bc, K, size_max, depth_max, stack_max); law.decode(row, K) -> tree | None; law.encode(tree, L)
law.machine_slots(L, stack_max); law.stack_depth(row)
law.fingerprint(bc, K, level, rx=None) -> tuple[str]            # section 7
law.network_fingerprint(bc, K, rx) -> str
law.pretty(row, K) -> str                                       # evaluator-side reports only
```

### 6.3 Equivalence obligations (tests `crucible6/tests/test_law_*.py`)
`eval_np == eval_jax` on >= 10,000 generated programs x random field values including int32 extremes, and on random
garbage words (`eval_np_machine == eval_jax`), with and without `jax_enable_x64`; `cell_fields` numpy == JAX;
generation deterministic and independent per reaction; every generated row valid within the budget.

## 7. Structural fingerprint and the registered E6 statistic

### 7.1 Canonical forms of one condition (nested: equal at a finer level implies equal at every coarser level)
AC-canonicalisation first: chains of the same associative operator (ADD, MUL, MIN, MAX, AND, OR) are flattened into
one n-ary node; children of commutative operators (ADD, MUL, MIN, MAX, EQ, AND, OR) are sorted by their canonical
strings (ADD and MUL are associative up to saturation, which only matters at int32 extremes).

| level | leaves | operators |
|---|---|---|
| `exact` (L2) | constants with values, `m<k><role>` species index and role [rev. 2: role added so that exact-equal implies shape-equal across worlds], `N.` for neighbour sums | names, SHR with k |
| `shape` (L1) | constants -> `c`; matter -> role of the species in the gated reaction (`mR` reactant, `mP` product, `mC` catalyst, `mO` other); heat / excite / bond by family; `N.` kept | names, SHR without k |
| `ops` (L0+) | every leaf -> `x` | names (commutative children re-sorted) |
| `skeleton` (L0) | every leaf -> `x` | arity classes: A = {+ - * min max}, U = >>, T = ITE, C = {< ==}, B = {and or}, N = not; all children sorted |

`law.network_fingerprint`: a 4-round Weisfeiler-Lehman hash of the species/reaction graph with stoichiometric edges
(`in<c>`, `out<c>`, `cat`), **regulatory edges** from every species a condition reads to its reaction (`rd`, `rdN` for
neighbour sums), and reaction nodes labelled by their condition's `shape` string. Species indices, constants and
energies never enter.

### 7.2 Why this is structural, not coefficient-level
No level contains a constant, a shift amount, an activation threshold, an energy or a species index: worlds that
differ only in such numbers have identical `shape`, `ops` and `skeleton` fingerprints. What the levels do contain is
the composition of the law: which operators are nested in which (skeleton: the nesting form; ops: which operations),
which physical quantities are related (shape), and how species regulate reactions they do not take part in (the
network's `rd` edges, a dependency structure the v1 chemistry did not have at all). The M1 artefact (R-E6-1: the
species count K entering the fingerprint) cannot recur: K, compositions and coefficient patterns enter no condition
level, and the parametric control below measures exactly that.

### 7.3 The E6 statistic (registered here, before any measurement on these seeds)
Sets (all with the v1 chemistry generator for reactions, `n_reactions` = the world's drawn R, conditions from
`law.generate`):

| set | config | seeds | role |
|---|---|---|---|
| REF | default WorldConfig, default LawBudget | 0..999 (1,000 worlds) | reference vocabulary |
| SAME | same as REF | 1,000,000..1,000,499 (500) | in-distribution control |
| OOD-LAW | default chemistry, `LawBudget(depth_max=6, size_max=16)` | 2,000,000..2,000,199 (200) | structural OOD |
| OOD-CHEM | M1 review's OOD chemistry (`n_atoms=5, max_atoms_per_species=5, n_species=10`), default LawBudget | 3,000,000..3,000,199 (200) | parametric control (the R-E6-1 artefact) |

For each level l: `V_l` = the set of condition fingerprints over REF. For a set X: `mech_unseen_l(X)` = fraction of
X's conditions whose fingerprint is not in `V_l`; `world_unseen_l(X)` = fraction of X's worlds with at least one
such condition. Also `net_unseen(X)` = fraction of X's worlds whose network fingerprint is not among REF's.

**Primary statistic:** `world_unseen_skeleton`. **Proposed E6 criterion** (for the lead to adopt or amend):
SAME <= 0.05 and OOD-CHEM <= 0.05 (the statistic has an in-distribution floor near 0 and is blind to parametric
change) and OOD-LAW >= 0.5. Reported alongside, not gating: all four levels, both rates, `net_unseen`, the split of
OOD-LAW conditions into those within the default limits (size <= 8, depth <= 4) and beyond them, and the number of
distinct skeletons per set. `shape`/`exact`/network levels are identity-level at the default budget (a fresh
same-budget world is almost always new there) and are reported to show exactly that, not as novelty evidence.

## 8. Cost (for workstream M's budget)
Measured with `jit(vmap(world))`, 64 worlds, 32 x 32 grid, K = 6, CPU (jax 0.12.1, x64 off), cores 80-87 **shared with
other workstreams' jobs**; interleaved with the v1 `jaxb.batch_step` on the same cores as a yardstick, minimum over 25
interleaved repeats (scratch script; reproducible with `python -m crucible6.law.bench` for the condition rows).
"fields" = `cell_fields` + `bond_degree` (18 planes); "cond" = `eval_jax` of R conditions of length L.

| per world-tick (64 worlds vmapped) | wall us | CPU us (all threads) | compile s |
|---|---|---|---|
| v1 `jaxb.batch_step` (yardstick) | 104.6 | 235 | |
| fields only | 27.4 | 52 | |
| fields + cond, L = 8, R = 8 (default) | 50.9 | 112 | 3.0 |
| fields + cond, L = 8, R = 32 | 106.0 | 215 | 1.8 |
| fields + cond, L = 16, R = 8 (OOD budget) | 112.1 | 214 | 3.5 |
| fields + cond, L = 16, R = 32 | 327.3 | 669 | 5.8 |
| fields + cond, L = 32, R = 8 | 191.8 | 385 | 10.6 |
| fields + cond, L = 32, R = 32 | 689.8 | 1682 | 12.9 |

Conditions alone cost about 0.3-0.6 ns per cell per condition word: 2.4-2.9 ns per cell-condition at L = 8, 9-10 ns at
L = 16, 20 ns at L = 32. At the default budget, L15 adds about +49% to a v1 step (more than half of it building the
18 field planes; jaxb can cut that by reusing the step's padded planes and computing only the neighbour sums the
world's programs read). Unbatched (B = 1) calls are overhead-dominated (about 200-600 us per call). Rejected
implementations and their measured cost are listed in 3.3; without the rev. 2 stack bound and opcode grouping,
L = 32 ran at 2.3-43 ms per world-tick (XLA stops fusing the unrolled graph).

## 9. Integration notes
### 9.1 gen (CD)
Draw `rx_cond = law.generate(cfg, seed, R)` (or `law.empty(R, L)` with `law_conditions = False`) after the v2
reaction params. Admission: (a) adds `law.validate(rx_cond, K, size_max, depth_max)`; (m5, reported, not gating)
per reaction, the fraction of the 2,000-tick no-agent run's cell-ticks in which its condition held among the cells
where all other tests passed, and the number of reactions whose condition never held. Note that admission (c)
"some spontaneous reaction fires" now also depends on the conditions.
### 9.2 ref (CD) / jaxb (M)
ref: `cond = law.eval_np(rx_cond, fields) != 0` once at the start of 5.4, AND it into each reaction's fire mask.
jaxb: `law.eval_jax(rx_cond, fields, cfg.m2.law.stack_max) != 0` once per tick, before the unrolled reaction loop
(vmapped over worlds by the caller; `rx_cond` padded with NOP rows to R_max; `stack_max` is a static Python int). Fields: `law.cell_fields(jnp, heat, e', law.bond_degree(jnp,
cell_bond), matter_planes)`.

## 10. Calibration record
The default budget and the fingerprint levels were calibrated on a pilot with seeds 5,000,000+ (disjoint from 7.3)
before this text was committed. Pilot (1,000 REF-like / 500 SAME-like / 200 OOD-LAW-like / 200 OOD-CHEM-like worlds):
skeleton vocabulary 37; world_unseen_skeleton SAME 0.000, OOD-CHEM 0.000, OOD-LAW 0.935; shape level SAME 0.94
(identity-level, as stated in 7.3). Mean condition size 5.5 (default) vs 9.4 (OOD-LAW); rejection rate 0.82 vs 0.96;
0 fallbacks.

### 10.1 Registered E6 measurement (sets of 7.3; `tests/test_law_e6.py`; report archived at
`/workspace/crucible6-runs/law-d2/e6_report.json`)
REF vocabularies: skeleton 36, ops 475, shape 3,615, exact 4,451 (from 5,204 conditions in 1,000 worlds).

| set | worlds / conditions | mean size / depth | rejection rate | world_unseen skeleton / ops / shape / exact | mech_unseen skeleton / ops / shape / exact | net_unseen | M1 simple fp unseen |
|---|---|---|---|---|---|---|---|
| SAME | 500 / 2,710 | 5.48 / 3.26 | 0.817 | **0.000** / 0.184 / 0.942 / 0.982 | 0.000 / 0.038 / 0.578 / 0.790 | 0.986 | 0.302 |
| OOD-LAW | 200 / 1,016 | 9.57 / 4.44 | 0.955 | **0.895** / 0.900 / 0.940 / 0.960 | 0.611 / 0.626 / 0.827 / 0.911 | 0.965 | 0.280 |
| OOD-CHEM | 200 / 660 | 5.50 / 3.25 | 0.815 | **0.000** / 0.100 / 0.770 / 0.820 | 0.000 / 0.032 / 0.608 / 0.814 | 1.000 | 1.000 |

The proposed criterion holds (SAME 0.000 <= 0.05, OOD-CHEM 0.000 <= 0.05, OOD-LAW 0.895 >= 0.5). Reading:
* The skeleton statistic has an in-distribution floor of exactly 0 (all 36 default skeletons occur among 1,000 worlds)
  and is blind to the parametric change that produced the M1 artefact (OOD-CHEM 0.000, while the M1 "simple
  fingerprint" calls 100% of OOD-CHEM and 30% of fresh same-budget worlds new).
* OOD-LAW novelty is entirely in compositions the default budget cannot produce: its 394 conditions within the default
  limits (size <= 8, depth <= 4) have 0.000 unseen skeletons; its 622 conditions beyond them have 0.998 unseen, with
  487 distinct new skeletons (517 skeletons in 200 OOD worlds vs 36 in 1,000 default worlds). This is the intended
  property (structure grows with the budget), not a fingerprint artefact, and it is also its limit: a world with the
  default budget never shows a skeleton outside the default vocabulary.
* shape / exact / network levels call 94-99% of fresh same-budget worlds new: they are identity-level hashes at this
  budget and are not novelty evidence (asserted in `test_identity_level_fingerprints_are_not_novelty_evidence`).

### 10.2 Other measurements (`tests/test_law_generate.py`, archived output `law-d2/tests_full.txt`)
* Complexity ladder (50 worlds x 8 conditions each): D3/S5 size 4.05, depth 2.67, 5 distinct skeletons; default
  D4/S8 5.51, 3.32, 31; D6/S16 9.20, 4.33, 229; D8/S32 14.58, 5.57, 332 (sizes cover the whole range up to S).
  Operator use grows too: ITE needs size >= 8 inside a comparison, so at the default budget it is feasible but rare
  (ITE nodes in 400 conditions: 0 at D3/S5, 4 at the default, 34 at D6/S16, 83 at D8/S32).
* Rejection rates (draws rejected / drawn): 0.73 (D3/S5), 0.82 (default), 0.96 (D6/S16); dominated by
  `constant_node` and `const_subtree`; 0 fallbacks anywhere.
* Nontrivial dynamics on realistic fields (real heat and matter from 8 v1 worlds run by `ref.step` for 100/200/300
  ticks, 21,624 non-rock cells; 1,600 default conditions): with a synthetic built-structure overlay (bonds and
  excitation on 1/4 of matter cells) 0.6% of conditions are always true and 0.4% always false. Without any structure
  (bond = excite = 0 everywhere, as in a v1 state) 23.8% are always true and 24.1% always false: about half of the
  default conditions depend on bonds or excitation, so in a world where nothing is built or excited about a quarter of
  the reactions never fire spontaneously. This is a design consequence for CD/lead (intervention opportunities vs
  spontaneous dynamics; admission (c)); `family_weights` tunes it without code changes.
* numpy == JAX: 11,000 typed programs (1,200 + 800 generated at the default and OOD budgets, 9,000 raw typed trees at
  L = 5..32 with constants up to 2^24) x 2,048 cells (realistic, uniform int32, extreme and mixed values): 0
  mismatches, int32 saturation exercised (704 saturating (program, node) pairs in a 1,500-program sample); random
  garbage words at L = 1..32 with stack_max 3, 8 and 64: 0 mismatches between `eval_np_machine` and `eval_jax`; the
  same with `jax_enable_x64` on and off (subprocesses).

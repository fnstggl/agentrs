# An independent incidence solver

The [buyer](challenge.py) and [native engine](challenge.cpp) adapt
the earlier partition challenger's sampled word search and medoid
selection. The finite state here is an assignment of ordered or
unordered edges to job types. Only measured words and prices enter
the fit. This method is specific to its own purchase design.

## Reproduction

Run from the evidence directory using a single CPU thread.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MAKESPAN_CHALLENGE_LIB="$(mktemp -d)/libmakespan_challenge.so"
g++ -std=c++17 -O3 -shared -fPIC makespan/challenge.cpp -o "$MAKESPAN_CHALLENGE_LIB"
python -m unittest makespan.test_challenge
python -m makespan.challenge_limits
python -m makespan.challenge_synthetic
```

## Identification from short orders

The third reading repeats job type zero at duration eight ten times.
Handoff pipelines the two steps and takes 88 ticks. Every other
family takes 160. Even the largest Handoff clean increment of 110
is below the smallest other increment of 160. Choose Handoff below
135 after orienting by the empty reading. Otherwise include the
serial option appropriate to that sign and all five Lane options
beside Coupled. Measure job types 0, 1, 2, 4, 8, 16 with durations
6, 1, 2, 3, 4, 5. Serial takes 42 ticks and the five alternatives
40, 38, 36, 34, 32. A physical conflict graph can realize the same
result. Continue testing the surviving controls against subsequent
orders. A surviving control is preferred over a dynamic fit and
triggers calibration purchases after nine observations.

Assign machine labels in order of first appearance. In Handoff,
introduce the first operation before the second. In Coupled, sort
each pair. Two previously unused machines introduced together
remain interchangeable until one of them is used separately.
Record such a twin by marking the second machine. When using only
one of a twin, choose the first and remove the mark. Distinguishing
both together is impossible. Pairs touching one old machine and
one new machine introduce the next unused label.

This enumerates each prefix once up to renaming and, for Coupled,
edge reversal. In fact any permutation fixing all indexed unordered
edges can exchange used vertices only when their incident job-index
sets agree. These sets agree precisely for unresolved twins. With u
used vertices and t unresolved twins the orbit size on the unordered
representation is 8! / ((8−u)! 2ᵗ). Handoff has t=0. All Coupled
prefixes of length m have a further common factor 2ᵐ from orientation.
Extension defers a new type if the **entire** legal expansion would
exceed 200,000 rows. Every acquired prefix constraint is evaluated
on every row. At no point does an overlarge extension truncate the
bank. The solver can stall if indistinguishable prefix variants
consume the row budget before all types are introduced.

Most adaptive orders use a sample of 640 rows weighted by orbit size.
Design chooses uncertain endpoints, recent types and mixtures of high
and variable durations. It tests random words and mutated elite orders
for Shannon entropy of terminal time. Up to 12 finalists are reranked
on the full current bank. A small complete bank with equal orbit
weights can also serve as the initial sample. After a single behavior
survives, alternate high and empty calibration orders.

After each reading decode the nearest currently attainable integer
time under the previous affine fit, discard all incompatible rows,
and refit the affine head. The finite support and its counts are exact
**conditional on the commissioning and hard time decisions**. Gaussian
noise can eliminate the truth. This is not the noisy-likelihood posterior.
At each cap reconstruct the state from purchases alone. For an unresolved
dynamic fit, draw 1,024 complete assignments and choose a representative
maximizing empirical exact-time agreement with other draws on 320
independent synthetic longer orders. Try up to eight sweeps of one-edge
changes, rejecting all edits that violate a decoded time. This is an
approximate prediction criterion. Only one assignment is returned.

## Scope and charges

The work counters include generated starts, mutations, null mutations,
full rerankings, all candidate schedule predictions, considered and
deferred expansion sizes, filtering, control checks, sampled completions,
local edit attempts, constraint calls and synthetic forecasts. Every
repeated design is charged. The duplicate counter detects repeated
admissions to the elite list only. Retained bytes count the machine rows
and symmetry metadata. Use the separate enclosing memory, compiler
and inference measurements for total resource use.

The summary's `survivors` are rows at the current introduced type
count. `canonical` also counts every unintroduced suffix recursively.
`labeled_worlds` restores orientation and the uniform machine labels.
`behaviors` counts distinct dynamic signatures when computed, with
null for an incomplete or large Coupled bank. Controls are reported
separately and never included in these dynamic counts. The tests check
mass conservation at every reachable prefix shape. An independent
Burnside calculation gives total orbit counts at all lengths up to 24.
A permutation with f fixed points and t transpositions fixes f(f−1)
ordered pairs and f(f−1)/2 + t unordered pairs. Average the corresponding
mth powers over all 8! permutations.

[Engineering checks](challenge_synthetic.json) use a separate simulator
on nine invented pairs and seven controls. At 16, Coupled hit 109/1,152
and Handoff 99/1,152. The full bank collapsed to one canonical assignment
on observations 23–25 for Coupled and 24–27 for Handoff. Both then hit
1,152/1,152 at 32. Controls were exact at both caps. These fixtures are
development checks from the challenger author. They provide no independent
assessment of actual group results. See [the all-word bounds](challenge_limits.md)
for the identification limits of **any** buyer.

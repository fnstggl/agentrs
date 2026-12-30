# Conventional inverse by departure constraints

From evidence/ with a fresh local shared object run

```sh
mkdir -p departure/.cache
g++ -std=c++17 -O3 -shared -fPIC departure/solver.cpp -o departure/.cache/libdeparture.so
export DEPARTURE_LIB="$PWD/departure/.cache/libdeparture.so"
python -B -m unittest departure.test_solver departure.test_identification
```

The [Python entry](solver.py) accepts `spec, stats = fit(x, y, scale=1)`.
Use integer arrays or lists of shapes (n,6,13) and (n,6), n from 1 to 32.
Scale 10 grants ten times the nominal search work. One sign fits every valid
device because all physical times are nonnegative. Any negative departure
determines the reversed orientation on valid data. A tie keeps the positive
sign. The returned spec omits this head. The [native implementation](solver.cpp)
uses public durations, gaps, replies and the supplied hypothesis grammar.

## Why orders can be removed

Let a job have arrival r, station durations p, sum T and observed positive
departure y after correcting the coding. For a join the elapsed time with
idle workers equals T minus the smaller arm total. At the next arrival all
previous jobs finish by the preceding departure. Hence the observed time is
between the idle time and that time plus max(0, previous departure − r).
Filter all 17,325 unordered arm partitions by these intervals. Examine
24³ orders per remaining partition. Canonicalize each graph with the smaller
first worker index on the first arm. With nonoverlapping jobs, detected by
the previous total duration fitting inside every arrival gap, no orders or
handoffs affect completion within a given partition. Count these supports
in closed form and sample representative orders.

For a chain let D(i) be the previous job's **release from worker i**.
Unrolling the current completion recurrence gives

```
y − T = max(r, max_i [ D(i) − sum(p over workers strictly before i) ]).
```

At a blocked handoff the release time is the maximum of completion and
the next worker's previous release. That extra maximum is already applied
in the next worker's start time. Thus it changes future occupancy without
adding another term in this equation. For a prefix set P followed by i,
the previous release is bounded below by the previous arrival plus the
previous durations through i, and above by the previous departure less
the remaining previous durations. Put

```
h(P,i) = sum(previous p − p over P) + previous p[i].
```

Every order edge must have h ≤ y − T − previous arrival. If y − T exceeds
r, at least one edge must have h ≥ y − T − (previous y − previous T).
The subset graph eliminates forbidden edges. Each suffix stores the union
of possible witnesses for the required bounds. Backtracking prunes only
when a still-missing witness is absent even from this union. Different
witnesses may be incompatible. Each surviving order is checked on the
actual lots, bounding every schedule between free and fully blocked
handoffs by monotonicity of max and addition. Within these bounds test
the free line and all 330 allowed handoff sets. The installed hypothesis
already occurs among the free orders.

## Work and decisions

Only `complete` results have exact `compatible` and `by_kind` counts.
`counted` excludes additional heuristic searches. On a cap or empty
support, keep a multi-start local search using adjacent or distant swaps,
insertions, reversals, changes of obstruction and restarts from viable
orders or partitions. A partial search can miss the true structure.
The main counter charges 24 units per ordinary cost call plus 12 per job
simulated, 12 per job per bound and 32 per DFS state. The nominal allowance
is 128 million units times scale. Reserve the final fifth for local search
(up to 48 starts of 300 proposals) and split the other part when both
classes need search. Checks occur between proposals or DFS expansions.
A current evaluation may finish across the limit. Preprocessing and
synthetic risk selection are extra. Report proposals including repeats,
evaluation calls including bounds, lots entered, jobs simulated, subset
checks, order and branch counts, cuts, closed-form samples and synthetic
lots separately. This counter is neither CPU time nor a count of all
machine instructions.

Keep up to 160 compatible representatives per class plus the installed
case when available. Select a single consistent model by estimated last
departure agreement on 512 independent synthetic eight-job loads. Prior
weights per graph relative to a serial order are 2 for a canonical join,
1/330 for a blocked order and 1 + 2·12! for the serial identity including
both installed cases. Scale for support subsampling within class. If the
support is empty, prioritize minimum measured absolute error of visited
models. Supply up to 32 distinct `survivors` in nondecreasing residual
order, recommended first, then spread across classes and synthetic response
profiles. `costs`, `weights` and `represented` align with this list.
The latter spreads each counted class mass over its listed representatives
where available, separating installed identity. The diverse shortlist is
not a random sample. Its weights are approximate for truncated or incomplete
searches. Neither the sampled medoid nor selection over untried examples is
guaranteed optimal.

## Structural uniqueness and limits

The grammar admits a distinguishing experiment for any two distinct
canonical specs. Normalize the sign first. One job with unit service
at two stations and zero elsewhere takes one tick exactly for opposite
join arms, two otherwise. These pair responses expose a complete bipartite
graph with four vertices per side and four isolated tail vertices, or
no edges for a single chain. Within a chain or join arm, two simultaneous
jobs with unit work only at a on the first and b on the second finish at
two ticks exactly if a precedes b. Blocking is invisible through this pair
because the first job encountered no congestion.

Given a chain order, load only two consecutive stations with three jobs
(1,6), (1,1), (5,1) at time zero. Service at the first station can finish
job two at tick two. If blocked it waits until tick seven for the second
station to accept the job. The final departure is 13 if blocked and 9
otherwise. Zero-work stations before the pair cannot delay an arrival
beyond the pair's own previous releases. Those afterward are available
at each output. The [tests](test_identification.py) cover every handoff
set and every adjacent position. Prepending zero jobs realizes these
experiments as last departures of either six or eight jobs. All eight-job
witnesses have positive probability under the stated fresh distribution.

This proves distinct behaviors over legal inputs within the specified
grammar after quotienting the arm swap. An exact singleton gives
identification conditional on this model and noiseless data. Several
survivors do not imply a large accuracy loss. The witness set need not
fit either acquisition budget, and a rare witness may never appear on
the scored sample. No learner credit or inference outside this grammar.

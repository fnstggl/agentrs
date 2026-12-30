# Final development draw, pinned before evaluation

Use the populations, vetoes and caps in relations_plan.md. Fixed seed 19
for each optimization, independent of device. Comparisons paired by seed,
never by pixel. No further study on this generator after this draw.

* From the first 128 labels do two local starts per arity. Keep five best
  distinct layouts. At 256 labels initialize up to two starts per arity
  from the first two nonempty layouts and bias priority toward previous
  layouts. Four starts per arity total at this step. Lock one program.
  Refit only its two-bin head at each cap. Separately try reopening at
  512 with four extra starts. Repeated evidence doubles the first 128
  rows at design, fits the head on the same real rows as everyone else.
* Cold alternatives have the full cumulative 6 then 10 starts per arity,
  including the identical learned scorer, conventional spectral/local
  solver with sparse power site ranking, scrambled logits and random
  starts. Compare local results before joining as well. Early exit on
  consistency. One join per cold alternative and one per live update
  if needed. Rank product at most 400000, at least 42 positive observations,
  at most 100000 tied pairs and 64 disjoint pairs, complete against top
  24. Cumulative live search can cost more, particularly reopening at 32.
  These are proposal allowances, not matched FLOPs or equal seconds.
  Record CPU timings, setup, attempted starts, join work and all outcomes.
* Replace first wire with first unused pixel. Reverse group order as a sham,
  restore original and deploy again. A cut can show wiring matters even in
  an engineered solver. It cannot by itself establish learning.
* Success requires the locked model over every actual rival at both caps
  and both structural classes and all earlier vetoes. Study is diagnostic.
  Preserve incomplete cases if interrupted. No benefit claim from observing
  the better of locked and updated. No access to device identity or goals
  in search. Inputs are passive here, no acquisition policy credit.

# Independent check of conventional population search

The reader uses stored public histories as inputs on all four fixed schedules. It checks transcript and prefix alignment, both opening readings and the resulting display offset, initial protection, paid residuals, choice of the logged minimum and identity for six reported structures per deadline. A separate NumPy simulator uses explicit pair comparisons. It reads no hidden configuration, goal or production search code.

On the first Direct history of Plain, both deadlines were also replayed from the public pseudorandom streams. These runs checked the full library and uniform proposal and loss digests, all annealing stages and restarts, temperature evidence, accepted counts, retained diversity, global minima and final populations. Synthetic observations, weighted vote values and rounded choices matched. The digest of the values uses the same contiguous row convention needed for reproducible floating reductions. The 16-choice was the recorded paid minimum. The fresh 32-choice used candidate 517. The minimum at that deadline was 27 in quarter units.

Across 96 changed cases the exact paid fits found among proposals fell from 94 at 16 to 16 at 32. The selected forecast fits fell from 93 to 10. For 61 of the latter 96 cases the largest estimated mode mass exceeded .99 despite a strictly positive best observed paid loss. A large annealed weight cannot certify correct identification. The forecast chose a strictly higher paid loss than available in 44 cases at 32. A useful control would constrain the medoid choice to the smallest observed loss stratum with the same proposals and synthetic votes. The difference in paid loss alone implies no direction for unseen performance.

This checks arithmetic in a finite sample of search paths. Full bank generation outside the two sampled fits, timing authenticity, global optimality, mixing, compiled graphs and held grades remain outside this reader. Reproduction on one CPU thread took about eight CPU seconds for the combined audit. From the evidence root use

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest carousel.review.test_observers
python -B -m carousel.review.search_read | cmp - carousel/review/search_read.json
```

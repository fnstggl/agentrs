# Team RD — failed / discarded ideas (what each taught)

(One line per discarded idea; details and run ids in dni/lab/LOG.jsonl, team RD.)
- **E3 / H-B4 "learn the representation from the statistics alone" (runs 794087e88fc6, 5466da9f6b79).** Within-class
  whitening computed only from cumulative (S, B, n) over a frozen random-CNN dictionary lifts held-out 10-shot NCM
  0.206→0.264 (s0) / 0.158→0.240 (s1) and full-data NCM 0.25→0.53 / 0.20→0.51, but the gain is complete after the FIRST
  10 classes (r1→r8: −0.001 / +0.003 at 10-shot). Ridge 10-shot +0.00 / +0.02; full-data ridge unchanged (0.555→0.558,
  0.537→0.537) exactly as THEORY RD-2 predicts (same hypothesis class). Taught: the exact archive-free class can learn
  a prior once, it cannot compound; "better features" without data must come from outside the tracked span.
- **E4 FMH-LA pilot (PROPOSAL_RD2), seed 0, not yet recorded.** Frozen stem trained on task 0 + 4-bit latent archive +
  immutable upper families + exact backfilled head: final 0.335 (all latents, 36 MB) / 0.317 (6.16 MB) vs replay-2000
  at 6.16 MB own 0.316 / transported 0.357; held-out probe 0.556 vs 0.642. Taught: a lower level frozen after 10 classes
  caps representation improvement; exact backfill cannot compensate for a weak frozen level.
- **Zero-padding new feature blocks (iff-*, all seeds so far).** Old/new avg final 0.10 vs linN 0.34 vs oracle 0.44:
  Thm 7.1 damage is large in practice; never use zero-padding for dense new families.
- **IFF learned families vs random (H-B1/H-B3, seed 0).** At 2048-d, CE / residual families give held-out probe 0.639 / 0.648 vs random 0.609 (init 0.466) and archive-free final 0.321 / 0.344 vs 0.311: most of the 'rising representation' is dimension growth; per-family probes 0.45-0.51 ~ untrained 0.466. Taught: narrow per-task families learn little reusable structure.

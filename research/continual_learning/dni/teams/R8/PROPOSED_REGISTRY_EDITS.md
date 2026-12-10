# R8 proposed registry edits (for the coordinator to merge; dev-seed evidence only)

## dni/FAILED_IDEAS.md

- [F-R8-1] Online feature learning on Split CIFAR-100 (E-B13, 20 x 5, one pass, batch 10, 0.16M CNN) vs NOT learning
  features: 8 random conv families (2,048-d) fixed at t = 0 + exact cumulative ridge head reach 0.348 / 0.351 (dev
  seeds 0 / 1; lam = n/1000: 0.358), above every online feature learner tried: ER 16 MiB with replay batch 50
  0.269 / 0.276, realistic 0.87M CNN + 10 % buffer 0.173, widened CNN (to 2.6M params) + ER 0.133, progressive
  columns 0.081 (+ replay 0.050), DER++ 0.105, GDumb 0.062, LwF / EWC / fine-tune 0.035 / 0.035 / 0.033. Only offline
  joint training is ahead (0.446). Confirms F-K-3 at 20 tasks. Its cost is state (33.6 MB float64 Gram at 2,048-d);
  at 9.5 MB the 720-d version (0.286) is still ahead of ER at 16 MiB. dni/teams/R8/CALIBRATION.md.
- [F-R8-2] On E-B14 (permuted MNIST, 1,000 tasks) no arm keeps both retention and plasticity: L2-init restores late
  acquisition to 0.93 of a fresh learner but has the lowest retention (0.116); random features + exact ridge retain
  best (0.211) but acquire at 0.25 of fresh; ER + continual backprop combine partially (0.65). Fine-tune with SGD
  momentum 0.9 collapses (0.40 of fresh late), with plain SGD it declines gradually (0.93): the regime must be fixed
  before registering.

## Benchmark notes (dni/FRONTIER.md or the R8 plan)

- E-B13 replay arms need the replay batch / iterations as a tuned knob: at replay batch 10 ER is flat between 4 and
  16 MiB (0.129 / 0.128); at 50 it is budget-sensitive (0.144 / 0.269).
- E-B15 (frozen CLIP ViT-B/32 + exact head) 0.765 vs from-scratch joint 0.446: the "freeze" answer dominates Split
  CIFAR-100; a linear head fine-tuned on the same frozen features forgets to 0.048 (task-IL 0.926).

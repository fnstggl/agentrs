# R2-ROUTE progress (session 2, CPU 48)

- [done] read preamble, README, RECOVERY, STATUS, SCHEMA, BRIEF, DIRECTIVE Part 5 §5,§10,§15,§16
- [done] read X3 PROPOSAL + proto; read H3 PROPOSAL + proto (learners.py, nsp.py, exp_streams.py), clr streams/core
- [done] skeletons R2-ROUTE_on_X3.md, R2-ROUTE_on_H3.md
- [done] checks/R2-ROUTE_on_X3_indist.py (.out/.json): agreement-region window -> id-acc 0.50 (impossibility), VFML
  posterior 0.99 on the WRONG version for B at n=200 (overconfident), MSE on s0>0.3 0.21 vs 3e-4
- [done] checks/R2-ROUTE_on_X3_window.py: saved v2 library; n=1 id 0.86/all6 0.40; straddling window collapses
  (changed vars 0.95->0.48 at 15/30); interleaved batch all6 0.013; obs noise 0.3 collapses; var-3 mis-reuse found
- [done] checks/R2-ROUTE_on_X3_return.py: well-specified A->B->C->A*->B->A works online (latency 0-18 steps);
  delta=0.05 absorbed into A (revision, A NMSE x3-4); noise x4 spawns a version (F8)
- [done] checks/R2-ROUTE_on_X3_online.py: X3 seed-0 run, end-to-end online routing per var 0.99 except var3 0.65;
  all-6 0.63; acc 0.44 in first 5 steps after a switch; var-3 true v1 was REUSED into v0's version at t=903
- [running] checks/R2-ROUTE_on_X3_T4null.py (t3 noise: 2-3 false spawns/run vs bound 0.68; M-tanh: up to 6, 317
  switches in 10k steps with no change)
- [next] X3_scaling, H3_conflict, H3_router, H3_duality; then fill reviews + KB entries
- [done] X3_T4null (t3: 20 false spawns / 8 runs vs bound 5.45; Gaussian 0; MechWorld no-change: 317 switches/10k)
- [done] X3_scaling (part1a.out + .out): J^2.6 per-step (H0), J^3.4 switching; 15.9 GiB at J=100; M up to 24 OK
- [done] R2-ROUTE_on_X3.md drafted in full (sections 0-8); KB entries C-R2ROUTE-1..9, Q-1..3, D-1..2 written
- [running] H3_conflict; [next] H3_router, H3_duality, H3 review
- [done] H3_conflict (LP5/ABCAB: router ACC 0.26-0.41 vs oracle 0.94; history router n=4 = oracle; mixed batch exact)
- [done] H3_router (cig worst-task routing 0.98->0.77; no unknown output; AUROC 0.94-0.999)
- [done] H3_duality (+_pertask): closed-form exact update learns at >=0.99 (2 probes), forgetting 0.68; Adam learns nothing
- [done] H3_replay12MB (3 seeds): byte-matched replay 0.756 vs kns-ridge-m2 0.741 (paired +0.015 [0.005,0.026])
- [done] R2-ROUTE_on_H3.md complete; KB entries C-R2ROUTE-1..16, Q-1..5, D-1..4 in R2-ROUTE_KB_ENTRIES.md
- STATE: ALL DELIVERABLES WRITTEN. No background process running.

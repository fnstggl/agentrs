#!/bin/bash
# LC job lists (lines of lc_cycle.py run arguments) for the phases of docs/LC.md.
#   lc_jobs.sh PHASE ROOT [WORLDS]      PHASE: p1 (L, NL, R) | p2 (ablations) | p3 (transfer / swap from p1 L) | p4 (other world)
P=$1; R=$2; W=${3:-"0 1 2 3 4 5 6 7"}
case $P in
  p1) for w in $W; do for a in L NL R; do echo "--arm $a --world $w --objectives train2 --out $R/p1/$a/w$w --keep-b"; done; done ;;
  p2) for w in $W; do for a in L1 Lh LnoA LnoH LnoT; do echo "--arm $a --world $w --objectives train2 --out $R/p2/$a/w$w --keep-b"; done; done ;;
  p3) for w in $W; do K=$R/p1/L/w$w/weights_final.pt
        echo "--arm L --world $w --objectives test --out $R/p3/E/w$w --init $K --init-groups exp,heads --keep-b"
        echo "--arm L --world $w --objectives test --out $R/p3/Ec/w$w --init $K --init-groups exp --keep-b"
        echo "--arm L --world $w --objectives test --out $R/p3/Eh/w$w --init $K --init-groups heads --keep-b"
        echo "--arm L --world $w --objectives test --out $R/p3/Ef/w$w --keep-b"
        echo "--arm NL --world $w --objectives test --out $R/p3/Enl/w$w --init $K --init-groups exp,heads --keep-b"
        echo "--arm NL --world $w --objectives test --out $R/p3/NLf/w$w --keep-b"
      done ;;
  p3h) for w in $W; do K=$R/p1/L/w$w/weights_final.pt       # where the knowledge lives: heads-only in-run learning
        echo "--arm Lh --world $w --objectives test --out $R/p3h/Hb/w$w --init $K --init-groups exp,heads --keep-b"
        echo "--arm Lh --world $w --objectives test --out $R/p3h/Hc/w$w --init $K --init-groups exp --keep-b"
        echo "--arm Lh --world $w --objectives test --out $R/p3h/Hh/w$w --init $K --init-groups heads --keep-b"
        echo "--arm Lh --world $w --objectives test --out $R/p3h/Hf/w$w --keep-b"
      done ;;
  p4) for w in $W; do K=$R/p1/L/w$w/weights_final.pt; x=$((w + 8))      # another world: other hidden mechanics
        echo "--arm L --world $x --objectives test --out $R/p4/Ex/w$x --init $K --init-groups exp,heads --keep-b"
        echo "--arm L --world $x --objectives test --out $R/p4/Efx/w$x --keep-b"
      done ;;
esac

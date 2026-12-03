#!/bin/bash
# Held-out evaluations of generation 2 (docs/MULTISCALE2.md): each starts when its learning run has finished.
#   ms2_cpu_eval.sh WT        (runs under WT/runs/cam_live/ms/cpu)
W=$1; export MS_WT=$W MS_THREADS=1 OMP_NUM_THREADS=1
S=$W/cam_live/scripts/ms_accept.sh; R=$W/runs/cam_live/ms/cpu
done_run() { python3 -c "import json,sys; d=json.load(open('$1')); sys.exit(0 if 'wall_s' in d else 1)" 2>/dev/null; }
one() {   # LEARNARM EVALARM WORLD SEED TAG FAMILY SETS XW
  local la=$1 ea=$2 w=$3 s=$4 tag=$5 fam=$6 sets=$7 xw=$8
  until done_run $R/w$w/learn_${la}_s${s}${tag}.json; do sleep 60; done
  MS_FAMILY=$fam MS_SETS="$sets" MS_EXTERNAL_WRITES=$xw MS_TAG=$tag nice -n 15 bash $S eval cpu $w $ea \
    $R/w$w/learn_${la}_s${s}${tag}/agent_checkpoint $s
}
for w in 0 1; do for s in 1 2; do
  one MS2u MS2u $w $s _procr SLS "lcl.base_read_bias=20" 1 &
  one MS2 MS2F $w $s _procr SLS "lcl.base_read_bias=20" 1 &
  one MS2 MS2n $w $s _procr SLS "lcl.base_read_bias=20" 1 &
  for a in L MS0 MS2u MS2us; do one $a $a $w $s _slc SLC "" 1 & done
  one MS2s MS2sF $w $s _slc SLC "" 1 &
  one MS2s MS2sn $w $s _slc SLC "" 1 &
done; done
wait
echo "evals done $(date -u +%FT%TZ)" >> $R/evals.done

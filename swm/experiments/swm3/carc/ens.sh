#!/bin/bash
# experiments/swm3/carc/ens.sh [step...] -- round 2 (results/swm3/carc/PREREG.md, "Round 2"): the suite + ensemble
# learner, run from macOS; every step runs inside the Colima VM, one process per step. The key is taken from this
# shell's environment and forwarded on ssh's stdin by scripts/vm/run.sh (never printed, never an argument).
#   proposer claude-haiku-5-5 (default):  ANTHROPIC_API_KEY must be set
#   proposer DeepSeek flash:              CARC_MODEL=ds-flash CARC_TAG=d30 experiments/swm3/carc/ens.sh ...
#                                         (DEEPSEEK_API_KEY must be set; reasoning on, bounded by --max-tokens, a cut
#                                         reply is repeated once with reasoning off; not run live in round 2)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE/../../.."
MODEL="${CARC_MODEL:-claude-haiku-5-5}"; TAG="${CARC_TAG:-e30}"; ROUNDS="${CARC_ROUNDS:-30}"
ESC="${CARC_ESCALATE:-}"   # effort of the waves after a dry wave ("" = off; the probe with "high" cost 10x and solved nothing more)
R="experiments/swm3/carc/vm.sh python experiments/swm3/carc/run.py"
C="--learner ens --model $MODEL --k 5 --min-agree 3 --max-calls 20 --max-buy 5 --max-tokens 16000 --resume"
[ -n "$ESC" ] && C="$C --escalate-effort $ESC"
[ -n "${CARC_STRONG:-}" ] && C="$C --strong-model $CARC_STRONG --strong-cap ${CARC_STRONG_CAP:-1.0}"
[ -n "${CARC_EXTRA:-}" ] && C="$C $CARC_EXTRA"
[ -n "${CARC_SPLIT:-}" ] && C="$C --split-rule $CARC_SPLIT"
steps="${*:-ours reset seen_ours seen_reset ho_ours ho_reset}"
for s in $steps; do
    case "$s" in
        ours)       $R stream --name ${TAG}_ours --arm ours --rounds $ROUNDS --cap 2.00 $C ;;
        reset)      $R stream --name ${TAG}_reset --arm reset --rounds $ROUNDS --cap 2.50 $C ;;
        seen_ours)  $R test --name ${TAG}_seen_ours --from ${CARC_FROM:-${TAG}_ours} --test seen --arm ours --cap 1.00 $C ;;
        seen_reset) $R test --name ${TAG}_seen_reset --from ${CARC_FROM:-${TAG}_ours} --test seen --arm reset --cap 1.50 $C ;;
        ho_ours)    $R test --name ${TAG}_ho_ours --from ${CARC_FROM:-${TAG}_ours} --test held-out --arm ours --cap 1.00 $C ;;
        ho_reset)   $R test --name ${TAG}_ho_reset --from ${CARC_FROM:-${TAG}_ours} --test held-out --arm reset --cap 1.00 $C ;;
    esac
    echo "== step $s exit $?"
done

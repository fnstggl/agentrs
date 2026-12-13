#!/bin/bash
# experiments/swm3/carc/shakedown.sh [step...] -- the pre-registered shake-down (results/swm3/carc/PREREG.md), run
# from macOS; every step runs inside the Colima VM, one process at a time. The DeepSeek key is read from the
# credentials note into this shell's environment and forwarded on ssh's stdin (never printed, never an argument).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE/../../.."
export DEEPSEEK_API_KEY=$(grep -o "sk-[a-f0-9]*" "$HOME/.claude/projects/-Users-beckettzahedi-Projects-agentrs/memory/swm_credentials.md" | head -1)
R="experiments/swm3/carc/vm.sh python experiments/swm3/carc/run.py"
steps="${*:-ours seen reset ho_ours ho_reset}"
for s in $steps; do
    case "$s" in
        ours)     $R stream --name s30_ours --arm ours --rounds 30 --cap 0.40 --resume ;;
        seen)     $R test --name s30_seen_ours --from s30_ours --test seen --arm ours --cap 0.10 --resume ;;
        reset)    $R stream --name s30_reset --arm reset --rounds 30 --cap 0.55 --resume ;;
        ho_ours)  $R test --name s30_ho_ours --from s30_ours --test held-out --arm ours --cap 0.15 --resume ;;
        ho_reset) $R test --name s30_ho_reset --from s30_ours --test held-out --arm reset --cap 0.15 --resume ;;
    esac
    echo "== step $s exit $?"
done

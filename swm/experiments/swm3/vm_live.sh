#!/bin/zsh
# Run a dev.py command live inside the VM from the frozen run snapshot. The API key is read from a local file on
# macOS and forwarded by scripts/vm/run.sh (stdin -> 0600 tmpfs file in the VM); it never appears on a command line.
# usage: vm_live.sh <dev.py args...>     (roots/outputs should live under $HOME/swm/runs/ in the VM)
export DEEPSEEK_API_KEY=$(grep -o "sk-[a-f0-9]*" /Users/beckettzahedi/.claude/projects/-Users-beckettzahedi-Projects-agentrs/memory/swm_credentials.md | head -1)
RUN=${SWM_RUN:-/Users/beckettzahedi/Projects/agentrs-swm3-run/swm}
exec $RUN/scripts/vm/run.sh -e DEEPSEEK_API_KEY -e ANTHROPIC_API_KEY -- env SWM_COST_LEDGER=/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl python experiments/swm3/dev.py "$@"

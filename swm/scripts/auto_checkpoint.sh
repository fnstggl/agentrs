#!/bin/bash
# scripts/auto_checkpoint.sh [interval seconds] [hours]: routinely commit and push work in progress.
# - agentrs-swm3 (swm3/main): stage swm/, refuse if a staged file looks like it holds a secret, commit, push.
# - agentrs-swm3-arch (swm3/arch) and agentrs-swm3-clb (swm3/clb-clean): push what their agents committed, unless a
#   changed file mentions the benchmark's do-not-train canary (public repo: no benchmark task text goes up).
# Never force-pushes; a rejected push is logged and retried next round.
set -u
INTERVAL="${1:-2700}"; HOURS="${2:-24}"; END=$(( $(date +%s) + HOURS * 3600 ))
P=/Users/beckettzahedi/Projects; LOG=/tmp/swm_auto_checkpoint.log
red() { sed -E 's/(github_pat_|ghp_)[A-Za-z0-9_]+/REDACTED/g'; }
secret() { grep -lE "sk-[a-f0-9]{20,}|sk-ant-[A-Za-z0-9_-]{10,}|github_pat_[A-Za-z0-9_]{10,}|ghp_[A-Za-z0-9]{20,}" "$@" 2>/dev/null | head -3; }
while [ "$(date +%s)" -lt "$END" ]; do
  {
    echo "== $(date '+%F %T')"
    cd "$P/agentrs-swm3" || exit 1
    if [ -z "$(git status --porcelain | grep -E '^(UU|AA|DU|UD)')" ] && [ ! -f .git/MERGE_HEAD ]; then
      git add -A swm >/dev/null 2>&1
      if ! git diff --cached --quiet; then
        bad=$(git diff --cached --name-only -z | xargs -0 -I{} sh -c 'test -f "{}" && echo "{}"' | tr '\n' '\0' | xargs -0 grep -lE "sk-[a-f0-9]{20,}|sk-ant-[A-Za-z0-9_-]{10,}|github_pat_[A-Za-z0-9_]{10,}|ghp_[A-Za-z0-9]{20,}" 2>/dev/null | head -3)
        if [ -n "$bad" ]; then echo "SECRET-LIKE CONTENT, not committing: $bad"; git reset -q
        else git commit -q -m "auto-checkpoint: work in progress ($(date '+%F %H:%M %Z')); partial results are not final

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" && echo "committed $(git rev-parse --short HEAD)"; fi
      fi
      git push -q origin swm3/main 2>&1 | red | grep -v '^remote:' | tail -2
    else echo "swm3/main: merge in progress, skipped"; fi
    for wb in "agentrs-swm3-arch swm3/arch" "agentrs-swm3-clb swm3/clb-clean" "agentrs-swm3-slbfix swm3/slbfix" "agentrs-swm3-synth swm3/synth"; do
      set -- $wb; w=$1; b=$2
      [ -d "$P/$w" ] || continue
      cd "$P/$w" || continue
      git rev-parse -q --verify "$b" >/dev/null || continue
      base=$(git rev-parse -q --verify "origin/$b" 2>/dev/null || git merge-base "$b" origin/swm3/main)
      [ "$(git rev-parse "$b")" = "$base" ] && continue
      if git diff --name-only "$base" "$b" | grep -v '\.gitignore$' | while read -r f; do git show "$b:$f" 2>/dev/null | grep -qi "canary" && echo "$f"; done | grep -q .; then
        echo "$b: a changed file mentions the benchmark canary, NOT pushed"
      else git push -q origin "$b" 2>&1 | red | grep -v '^remote:' | tail -2; echo "$b pushed $(git rev-parse --short "$b")"; fi
    done
  } >> "$LOG" 2>&1
  sleep "$INTERVAL"
done

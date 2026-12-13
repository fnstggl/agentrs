#!/bin/bash
# Round-2 freeze (PREREG_round2.md, "Freeze"). Records the git tree hashes of the working tree's swm/src,
# swm/experiments/p2, swm/tests and swm/archaeology/raw/P2_env (the AB dev/held-out reservation the env reads), using a temporary index (the real index, HEAD and the working tree are not
# touched), and exports exactly those trees as the snapshot that every round-2 run imports.
# After the coordinator commits, `git rev-parse <commit>:swm/src` must equal the recorded src tree.
set -eu
cd /home/user/agentrs
TMPI=$(mktemp)
trap 'rm -f "$TMPI"' EXIT
export GIT_INDEX_FILE=$TMPI
git read-tree HEAD
git add -A swm/src swm/experiments/p2 swm/tests swm/archaeology/raw/P2_env
# Other teams' uncommitted work in progress stays out: those paths are taken from HEAD (R2_EXCLUDE overrides).
EXCL=${R2_EXCLUDE-swm/src/swm2/skills swm/tests/swm2/skills}
LEFT_OUT=""
if [ -n "$EXCL" ]; then
  LEFT_OUT=$(env -u GIT_INDEX_FILE git status --short -- $EXCL | tr '\n' ';')
  git reset -q HEAD -- $EXCL
fi
T_SRC=$(git write-tree --prefix=swm/src/)
T_EXP=$(git write-tree --prefix=swm/experiments/p2/)
T_TST=$(git write-tree --prefix=swm/tests/)
T_ENV=$(git write-tree --prefix=swm/archaeology/raw/P2_env/)
SN=${R2_SNAP_ROOT:-/home/user/swm_ext/p2_snapshots}/r2_${T_SRC:0:12}
if [ -e "$SN" ]; then echo "snapshot exists: $SN"; cat "$SN/SNAPSHOT.txt"; exit 0; fi
mkdir -p "$SN/src" "$SN/experiments/p2" "$SN/tests" "$SN/archaeology/raw/P2_env"
git archive "$T_SRC" | tar -x -C "$SN/src"
git archive "$T_EXP" | tar -x -C "$SN/experiments/p2"
git archive "$T_TST" | tar -x -C "$SN/tests"
git archive "$T_ENV" | tar -x -C "$SN/archaeology/raw/P2_env"
(cd "$SN" && find src experiments tests archaeology -type f | LC_ALL=C sort | xargs sha256sum) > "$SN/files.sha256"
{
  echo "head $(git rev-parse HEAD)"
  echo "tree_src $T_SRC"
  echo "tree_experiments_p2 $T_EXP"
  echo "tree_tests $T_TST"
  echo "tree_archaeology_raw_P2_env $T_ENV"
  echo "files_sha256 $(sha256sum "$SN/files.sha256" | cut -d' ' -f1)"
  echo "excluded_paths_at_HEAD $EXCL"
  echo "working_changes_left_out $LEFT_OUT"
  echo "created $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$SN/SNAPSHOT.txt"
env -u GIT_INDEX_FILE git status --short swm/src swm/experiments/p2 swm/tests swm/archaeology/raw/P2_env > "$SN/working_status.txt"
chmod -R a-w "$SN/src" "$SN/experiments" "$SN/tests" "$SN/archaeology"
echo "$SN"
cat "$SN/SNAPSHOT.txt"

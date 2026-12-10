#!/bin/bash
# Back up a lossless evidence-archive directory to a GitHub pre-release (user request, 2026-12-09/10).
# usage: release_tree.sh <archives dir> <tag> <release name> <body text> [with-manifests]
# Assets: every <run>.tar.zst (all < 2 GB), optionally every <run>.MANIFEST.sha256 compressed with zstd, and
# SHA256SUMS. Staging only in the scratchpad. The token comes from git's credential helper (via the repo) and is never
# printed or written to disk.
set -euo pipefail
A=$1; TAG=$2; NAME=$3; BODYTXT=$4; WITHMAN=${5:-}
REPO=fnstggl/agentrs
STAGE=${STAGE_ROOT:-/tmp}/stage-$TAG
COMMIT=$(git -C /workspace/agentrs-wt-c6 rev-parse origin/feat/crucible-6-universe)
T=$(printf 'protocol=https\nhost=github.com\n\n' | git -C /workspace/agentrs-wt-c6 credential fill 2>/dev/null | sed -n 's/^password=//p')
[ -n "$T" ] || { echo "no token"; exit 1; }
api() { curl -sS -m 60 -H "Authorization: Bearer $T" -H "Accept: application/vnd.github+json" "$@"; }
mkdir -p "$STAGE"
FILES=()
for f in "$A"/*.tar.zst; do
  [ "$(stat -c %s "$f")" -lt 2000000000 ] || { echo "too large for one asset: $f"; exit 1; }
  FILES+=("$f")
done
if [ -n "$WITHMAN" ]; then
  for m in "$A"/*.MANIFEST.sha256; do
    z="$STAGE/$(basename "$m").zst"; [ -f "$z" ] || zstd -19 -q -f -o "$z" "$m"; FILES+=("$z")
  done
fi
( cd "$A" && sha256sum *.tar.zst ) > "$STAGE/SHA256SUMS"
[ -n "$WITHMAN" ] && ( cd "$STAGE" && sha256sum *.MANIFEST.sha256.zst ) >> "$STAGE/SHA256SUMS"
FILES+=("$STAGE/SHA256SUMS")

RID=$(api "https://api.github.com/repos/$REPO/releases/tags/$TAG" | python3 -c "import sys,json; print(json.load(sys.stdin).get('id',''))")
if [ -z "$RID" ]; then
  BODY=$(python3 -c "import json,sys; print(json.dumps({'tag_name':sys.argv[1],'target_commitish':sys.argv[2],'prerelease':True,'name':sys.argv[3],'body':sys.argv[4]}))" "$TAG" "$COMMIT" "$NAME" "$BODYTXT")
  RID=$(api -X POST "https://api.github.com/repos/$REPO/releases" -d "$BODY" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('id',''))")
fi
[ -n "$RID" ] || { echo "release creation failed"; exit 1; }
echo "release $TAG id $RID on $COMMIT"
EXIST=$(api "https://api.github.com/repos/$REPO/releases/$RID/assets?per_page=100" | python3 -c "import sys,json; print(' '.join(a['name']+':'+str(a['size']) for a in json.load(sys.stdin)))")
for p in "${FILES[@]}"; do
  n=$(basename "$p"); sz=$(stat -c %s "$p")
  if echo " $EXIST " | grep -q " $n:$sz "; then echo "skip $n"; continue; fi
  code=$(curl -sS -o "$STAGE/.resp" -w '%{http_code}' -H "Authorization: Bearer $T" -H "Content-Type: application/octet-stream" \
    -X POST --upload-file "$p" "https://uploads.github.com/repos/$REPO/releases/$RID/assets?name=$n")
  echo "[$(date -u +%FT%TZ)] $n ($sz) http $code"
  [ "$code" = 201 ] || { echo "upload failed for $n"; exit 1; }
done
api "https://api.github.com/repos/$REPO/releases/$RID/assets?per_page=100" | python3 -c "
import sys,json,os
assets={a['name']:a['size'] for a in json.load(sys.stdin)}
ok=all(assets.get(os.path.basename(p))==os.path.getsize(p) for p in sys.argv[1:])
print('assets', len(sys.argv)-1, 'ALL SIZES OK' if ok else 'SIZE MISMATCH')
" "${FILES[@]}"
unset T
echo "https://github.com/$REPO/releases/tag/$TAG"

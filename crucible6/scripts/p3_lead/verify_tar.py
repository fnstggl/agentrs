"""Stream a tar from stdin and check every regular file against a sha256sum manifest: no missing, no extra, all equal.
Exits non-zero on any mismatch."""
import hashlib
import sys
import tarfile

man = {}
with open(sys.argv[1]) as fh:
    for line in fh:
        h, p = line.rstrip("\n").split("  ", 1)
        man[p] = h
seen = {}
with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as tf:
    for m in tf:
        if not m.isfile():
            continue
        f = tf.extractfile(m)
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
        seen[m.name] = h.hexdigest()
missing = sorted(set(man) - set(seen))
extra = sorted(set(seen) - set(man))
bad = sorted(p for p in man if p in seen and seen[p] != man[p])
print(f"manifest={len(man)} archived={len(seen)} missing={len(missing)} extra={len(extra)} mismatched={len(bad)}")
if missing or extra or bad:
    print("FIRST PROBLEMS:", missing[:3], extra[:3], bad[:3])
    sys.exit(1)

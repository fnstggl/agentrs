"""G4-act: credential scan of live run directories and committed live evidence (read-only; values never printed).

Uses tools/secret_scan.py's own sources: the real credentials held on this machine (``real_secrets()``: read
in-process, compared as bytes and in base64 / hex / URL- and JSON-escaped forms, never printed or written) and the
credential-shaped pattern ``PAT``. Every regular file under each given root is read as raw bytes (gzip / xz / bz2
decompressed) except the directories that legitimately hold credentials or keys (``vault/``, ``auth/keys/``,
``operator/``, ``*.key``), which are skipped unread. Output: per root the number of files scanned and the paths of
hits with the kind of hit (real / pattern) -- no value, no excerpt.

    python3 run_secret_scan.py <tools dir of the milestone copy> <root> [<root> ...]
"""
import base64
import bz2
import gzip
import json
import lzma
import os
import sys
import urllib.parse

SKIP_DIRS = {"vault", "keys", "operator", "secrets"}   # credential stores by design (verifier/secrets: the verifier uid's 0600 copy)
SKIP_SUFFIX = (".key",)


def forms(v: bytes):
    out = {v, base64.b64encode(v), base64.urlsafe_b64encode(v), v.hex().encode(),
           urllib.parse.quote(v.decode("utf-8", "ignore"), safe="").encode(), json.dumps(v.decode("utf-8", "ignore"))[1:-1].encode()}
    return [f for f in out if len(f) >= 8]


def expand(data: bytes):
    yield data
    for fn in (gzip.decompress, lzma.decompress, bz2.decompress):
        try:
            yield fn(data)
        except Exception:  # noqa: BLE001
            continue


def main():
    sys.path.insert(0, os.path.abspath(sys.argv[1]))
    import secret_scan as S  # the milestone's tool
    secrets = S.real_secrets()
    print(f"real credentials loaded (count only): {len(secrets)}")
    needles = [f for v in secrets for f in forms(v)]
    total_hits = 0
    for root in sys.argv[2:]:
        n, hits = 0, []
        for dp, dn, fns in os.walk(root):
            dn[:] = [d for d in dn if d not in SKIP_DIRS]
            for fn in fns:
                if fn.endswith(SKIP_SUFFIX):
                    continue
                p = os.path.join(dp, fn)
                if os.path.islink(p) or not os.path.isfile(p):
                    continue
                try:
                    with open(p, "rb") as f:
                        data = f.read()
                except OSError:
                    continue
                n += 1
                kinds = set()
                for blob in expand(data):
                    if any(x in blob for x in needles):
                        kinds.add("REAL")
                    if S.PAT.search(blob):
                        kinds.add("pattern")
                if kinds:
                    hits.append((os.path.relpath(p, root), sorted(kinds)))
        total_hits += len(hits)
        print(f"{root}: {n} files scanned, {len(hits)} with hits")
        for p, k in hits:
            print(f"   {k} {p}")
    sys.exit(4 if total_hits else 0)


if __name__ == "__main__":
    main()

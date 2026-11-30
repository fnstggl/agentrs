"""Fetch Git LFS objects of a checkout directly through GitHub's LFS batch API, in parallel, verifying sha256, and
replace the pointer files in place (used when ``git lfs pull`` stalls). The token is read from a file (never echoed).

    python tools/lfs_fetch.py REPO_DIR SUBDIR [--token-file /root/.secrets/github_token] [--threads 8]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.request

PTR = re.compile(rb"^version https://git-lfs.github.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize (\d+)\n?$")


def pointers(root: str):
    for dp, _, fns in os.walk(root):
        for fn in fns:
            p = os.path.join(dp, fn)
            try:
                if os.path.getsize(p) > 300:
                    continue
                with open(p, "rb") as f:
                    m = PTR.match(f.read())
            except OSError:
                continue
            if m:
                yield p, m.group(1).decode(), int(m.group(2))


def remote_url(repo: str) -> str:
    u = subprocess.check_output(["git", "-C", repo, "remote", "get-url", "origin"], text=True).strip()
    return u[:-4] if u.endswith(".git") else u


def batch(url: str, token: str, objs):
    req = urllib.request.Request(url + ".git/info/lfs/objects/batch", method="POST", data=json.dumps(
        {"operation": "download", "transfers": ["basic"],
         "objects": [{"oid": o, "size": s} for o, s in objs]}).encode(),
        headers={"Accept": "application/vnd.git-lfs+json", "Content-Type": "application/vnd.git-lfs+json"})
    import base64
    req.add_header("Authorization", "Basic " + base64.b64encode(f"x-access-token:{token}".encode()).decode())
    with urllib.request.urlopen(req, timeout=120) as r:
        return {o["oid"]: o for o in json.load(r)["objects"]}


def fetch(path: str, oid: str, size: int, href: str, headers) -> str:
    tmp = path + ".lfs_tmp"
    h = hashlib.sha256()
    req = urllib.request.Request(href, headers=headers or {})
    with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            h.update(b)
            f.write(b)
    if h.hexdigest() != oid or os.path.getsize(tmp) != size:
        os.remove(tmp)
        raise RuntimeError(f"checksum mismatch: {path}")
    os.replace(tmp, path)
    return path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("subdir")
    ap.add_argument("--token-file", default="/root/.secrets/github_token")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    token = open(a.token_file).read().strip()
    url = remote_url(a.repo)
    todo = list(pointers(os.path.join(a.repo, a.subdir)))
    print(f"{len(todo)} pointer files, {sum(s for _, _, s in todo) / 1e9:.2f} GB", flush=True)
    done = 0
    for i in range(0, len(todo), 50):
        chunk = todo[i:i + 50]
        info = batch(url, token, {(o, s) for _, o, s in chunk})
        with cf.ThreadPoolExecutor(a.threads) as ex:
            futs = []
            for p, o, s in chunk:
                act = (info.get(o) or {}).get("actions", {}).get("download")
                if not act:
                    print(f"no download action for {p}: {info.get(o)}", flush=True)
                    continue
                futs.append(ex.submit(fetch, p, o, s, act["href"], act.get("header")))
            for f in cf.as_completed(futs):
                try:
                    f.result()
                    done += 1
                except Exception as e:  # noqa: BLE001
                    print(f"failed: {e}", flush=True)
        print(f"{done}/{len(todo)} fetched", flush=True)
    return 0 if done == len(todo) else 1


if __name__ == "__main__":
    sys.exit(main())

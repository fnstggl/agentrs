"""Off-box backup of CAM Live learning state as GitHub Release assets (no Git LFS quota; no storage charge on a public
repository). Each backup is one release ``ckpt-camlive-<label>``: a tar of the given paths split into parts of at
most 1.9 GB, a ``MANIFEST.json`` (sha256 of every part and of every file inside), and ``RESTORE.txt``.

Exclusions (never uploaded): credential vaults, keys, verifier secrets, browser profiles, sockets, lock files; every
file is also scanned for the literal values of the credentials named by --secret-file (and for common token shapes)
and the backup is refused if one appears. ``--verify`` downloads the parts again and checks their sha256.

    python tools/release_backup.py --label LABEL --target feat/cam-live [--verify] [--secret-file F ...] PATH ...
    python tools/release_backup.py --restore TAG --out DIR          # download, check, unpack
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request

API = "https://api.github.com/repos/fnstggl/agentrs"
UPLOAD = "https://uploads.github.com/repos/fnstggl/agentrs"
PART = 1_900_000_000
EXCLUDE = ["*/vault", "*/vault/*", "*/auth/keys*", "*/verifier/secrets*", "*/secrets*", "*browser_profile*",
           "*/profiles/*", "*.sock", "*.lock", "*operator_ed25519*", "*.pem", "*/.warm-src-*", "*/runtime.pid"]
TOKEN_SHAPES = [re.compile(rb"github_pat_[A-Za-z0-9_]{40,}"), re.compile(rb"ghp_[A-Za-z0-9]{30,}"),
                re.compile(rb"[MN][A-Za-z0-9_-]{23,25}\.[A-Za-z0-9_-]{6}\.[A-Za-z0-9_-]{27,40}")]


def token() -> str:
    return open(os.environ.get("GITHUB_TOKEN_FILE", "/root/.secrets/github_token")).read().strip()


def api(method: str, url: str, data: bytes = b"", ctype: str = "application/json") -> dict:
    req = urllib.request.Request(url, method=method, data=data or None,
                                 headers={"Authorization": f"Bearer {token()}", "Accept": "application/vnd.github+json",
                                          "Content-Type": ctype, "User-Agent": "camlive-backup"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        body = r.read()
    return json.loads(body) if body else {}


def excluded(path: str) -> bool:
    return any(fnmatch.fnmatch(path, p) for p in EXCLUDE)


def scan(paths, secrets):
    bad = []
    for root in paths:
        for dp, dns, fns in os.walk(root):
            dns[:] = [d for d in dns if not excluded(os.path.join(dp, d))]
            for fn in fns:
                p = os.path.join(dp, fn)
                if excluded(p) or os.path.islink(p):
                    continue
                try:
                    with open(p, "rb") as f:
                        blob = f.read()
                except OSError:
                    continue
                if any(s and s in blob for s in secrets) or (len(blob) < 64_000_000 and
                                                              any(r.search(blob) for r in TOKEN_SHAPES)):
                    bad.append(p)
    return bad


def backup(a) -> int:
    secrets = [open(f, "rb").read().strip() for f in a.secret_file if os.path.exists(f)]
    bad = scan(a.paths, secrets)
    if bad:
        print("refused: credential material found in", bad[:10], file=sys.stderr)
        return 3
    tag = f"ckpt-camlive-{a.label}"
    work = tempfile.mkdtemp(prefix="camlive-backup-", dir=a.work)
    tar_path = os.path.join(work, f"{tag}.tar")
    files = {}
    with tarfile.open(tar_path, "w") as tf:
        for root in a.paths:
            base = os.path.dirname(os.path.abspath(root))

            def filt(ti, base=base):
                full = os.path.join(base, ti.name)
                if excluded(full):
                    return None
                return ti
            tf.add(root, arcname=os.path.relpath(os.path.abspath(root), base), filter=filt)
    with tarfile.open(tar_path) as tf:
        for m in tf.getmembers():
            if m.isfile():
                h = hashlib.sha256()
                f = tf.extractfile(m)
                for b in iter(lambda: f.read(1 << 22), b""):
                    h.update(b)
                files[m.name] = {"sha256": h.hexdigest(), "size": m.size}
    parts = []
    with open(tar_path, "rb") as f:
        i = 0
        while True:
            chunk = f.read(PART)
            if not chunk:
                break
            pp = f"{tar_path}.part{i:03d}"
            with open(pp, "wb") as g:
                g.write(chunk)
            parts.append({"name": os.path.basename(pp), "size": len(chunk),
                          "sha256": hashlib.sha256(chunk).hexdigest()})
            i += 1
    os.remove(tar_path)
    commit = subprocess.check_output(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse", "HEAD"],
                                     text=True).strip()
    manifest = {"tag": tag, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "code_commit": commit,
                "paths": [os.path.abspath(p) for p in a.paths], "parts": parts, "files": files, "note": a.note}
    with open(os.path.join(work, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    restore = (f"Restore: python cam_live/tools/release_backup.py --restore {tag} --out DIR\n"
               f"(or download every part, cat {tag}.tar.part* > {tag}.tar, check MANIFEST.json, tar xf)\n"
               f"Code commit: {commit}\nNote: {a.note}\n")
    with open(os.path.join(work, "RESTORE.txt"), "w") as f:
        f.write(restore)
    rel = api("POST", f"{API}/releases", json.dumps({"tag_name": tag, "target_commitish": a.target, "name": tag,
                                                     "body": a.note + "\n\n" + restore, "draft": False,
                                                     "prerelease": True}).encode())
    rid = rel["id"]
    for name in [p["name"] for p in parts] + ["MANIFEST.json", "RESTORE.txt"]:
        path = os.path.join(work, name)
        with open(path, "rb") as f:
            data = f.read()
        api("POST", f"{UPLOAD}/releases/{rid}/assets?name={name}", data, "application/octet-stream")
        print(f"uploaded {name} ({len(data) / 1e6:.1f} MB)", flush=True)
        if name.startswith(f"{tag}.tar.part"):
            os.remove(path)
    print(json.dumps({"tag": tag, "release": rel.get("html_url"), "parts": len(parts), "files": len(files)}))
    try:
        if a.verify:
            return verify(tag, os.path.join(work, "verify"))
        return 0
    finally:
        # the work directory (manifest, the verification download: a full copy of the backup) is removed once the
        # backup is uploaded and checked - left behind, every 2-hourly backup kept ~2.5 GB (live 2026-12-02: 57 GB,
        # the run paused for lack of space)
        import shutil
        shutil.rmtree(work, ignore_errors=True)


def download(tag: str, out: str) -> dict:
    rel = api("GET", f"{API}/releases/tags/{tag}")
    os.makedirs(out, exist_ok=True)
    got = {}
    for asset in rel["assets"]:
        req = urllib.request.Request(asset["url"], headers={"Authorization": f"Bearer {token()}",
                                                            "Accept": "application/octet-stream",
                                                            "User-Agent": "camlive-backup"})
        p = os.path.join(out, asset["name"])
        h = hashlib.sha256()
        with urllib.request.urlopen(req, timeout=3600) as r, open(p, "wb") as f:
            for b in iter(lambda: r.read(1 << 22), b""):
                h.update(b)
                f.write(b)
        got[asset["name"]] = h.hexdigest()
    return got


def verify(tag: str, out: str) -> int:
    got = download(tag, out)
    man = json.load(open(os.path.join(out, "MANIFEST.json")))
    bad = [p["name"] for p in man["parts"] if got.get(p["name"]) != p["sha256"]]
    print(json.dumps({"verified": not bad, "tag": tag, "parts": len(man["parts"]), "mismatch": bad}))
    return 0 if not bad else 1


def restore(a) -> int:
    if verify(a.restore, a.out):
        return 1
    man = json.load(open(os.path.join(a.out, "MANIFEST.json")))
    tar_path = os.path.join(a.out, f"{a.restore}.tar")
    with open(tar_path, "wb") as g:
        for p in man["parts"]:
            with open(os.path.join(a.out, p["name"]), "rb") as f:
                for b in iter(lambda: f.read(1 << 22), b""):
                    g.write(b)
            os.remove(os.path.join(a.out, p["name"]))
    with tarfile.open(tar_path) as tf:
        tf.extractall(a.out, filter="data")
    os.remove(tar_path)
    bad = []
    for name, meta in man["files"].items():
        p = os.path.join(a.out, name)
        if not os.path.exists(p) or hashlib.sha256(open(p, "rb").read()).hexdigest() != meta["sha256"]:
            bad.append(name)
    print(json.dumps({"restored": a.out, "files": len(man["files"]), "file_mismatch": bad[:20]}))
    return 0 if not bad else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--label", default="")
    ap.add_argument("--target", default="feat/cam-live")
    ap.add_argument("--note", default="")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--secret-file", action="append", default=["/root/.secrets/github_token",
                                                                "/root/.config/camlive/discord_bot_token"])
    ap.add_argument("--work", default=None)
    ap.add_argument("--restore", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.restore:
        return restore(a)
    if not a.label or not a.paths:
        ap.error("--label and PATH are required")
    return backup(a)


if __name__ == "__main__":
    sys.exit(main())

"""Download the pinned Hugging Face models Crucible's semantic layer uses, without any token, and verify them.

Usage: python fetch_models.py <crucible_src_dir> <out_manifest.json>
Revisions: encoders from crucible.semantic.encoders.models.SPECS (downloaded with exactly its file list, as fetch() does);
language models from crucible/semantic/data/routing.json (report.results[*].model.revision).
"""
import fnmatch
import hashlib
import json
import os
import sys
import time

src, out_path = sys.argv[1], sys.argv[2]
sys.path.insert(0, src)
os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ.pop("HF_TOKEN", None)
os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)

from huggingface_hub import HfApi, snapshot_download  # noqa: E402
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError  # noqa: E402

from crucible.semantic.encoders.models import SPECS  # noqa: E402  (pure-python module, numpy only at import)

CACHE = os.path.join(os.environ["HF_HOME"], "hub")
api = HfApi()

jobs = []
for role, s in SPECS.items():
    jobs.append({"role": f"encoder:{role}", "repo": s.repo, "revision": s.revision, "allow": list(s.files),
                 "source": "crucible/semantic/encoders/models.py SPECS"})
routing = json.load(open(os.path.join(src, "crucible", "semantic", "data", "routing.json")))
for r in routing["report"]["results"]:
    m = r["model"]
    if m.get("kind") == "language_model":
        jobs.append({"role": "language_model", "repo": m["name"], "revision": m["revision"], "allow": None,
                     "params_recorded": m.get("params"), "source": "crucible/semantic/data/routing.json"})

# for LMs: everything needed by AutoTokenizer/AutoModelForCausalLM from safetensors; skip onnx/gguf/bin/etc.
LM_KEEP = ["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "LICENSE*", "README.md"]
LM_DROP = ["onnx/*", "runs/*", "*/*"]          # top-level files only


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


report = []
for j in jobs:
    rec = dict(j)
    t0 = time.time()
    try:
        info = api.model_info(j["repo"], revision=j["revision"], files_metadata=True, token=False)
    except GatedRepoError as e:
        rec.update(status="gated_skipped", error=str(e)[:300]); report.append(rec); continue
    except RepositoryNotFoundError as e:
        rec.update(status="not_found", error=str(e)[:300]); report.append(rec); continue
    rec["gated"] = getattr(info, "gated", None)
    rec["resolved_sha"] = info.sha
    sib = {s.rfilename: s for s in info.siblings}
    if j["allow"] is None:
        files = [f for f in sib if any(fnmatch.fnmatch(f, p) for p in LM_KEEP)
                 and not any(fnmatch.fnmatch(f, p) for p in LM_DROP)]
    else:
        files = [f for f in j["allow"] if f in sib]
        rec["missing_in_repo"] = [f for f in j["allow"] if f not in sib]
    rec["skipped_repo_files"] = sorted(set(sib) - set(files))
    if info.gated:
        rec.update(status="gated_skipped"); report.append(rec); continue
    snap = snapshot_download(j["repo"], revision=j["revision"], allow_patterns=files, cache_dir=CACHE, token=False)
    rec["snapshot"] = snap
    rec["files"] = []
    total = 0
    ok = True
    for f in sorted(files):
        p = os.path.join(snap, f)
        size = os.path.getsize(p)
        total += size
        entry = {"file": f, "bytes": size}
        s = sib[f]
        if s.lfs is not None:
            got = sha256(p)
            entry["sha256"] = got
            entry["lfs_sha256_expected"] = s.lfs.sha256
            entry["verified"] = got == s.lfs.sha256
            ok &= entry["verified"]
        else:
            entry["git_blob_id"] = s.blob_id
        rec["files"].append(entry)
    rec["bytes_total"] = total
    rec["status"] = "ok" if ok and rec["resolved_sha"] == j["revision"] else "verify_failed"
    rec["seconds"] = round(time.time() - t0, 1)
    report.append(rec)
    print(f"{rec['status']:>14}  {j['repo']}@{j['revision'][:12]}  {total/1e6:9.1f} MB  {rec['seconds']}s", flush=True)

with open(out_path, "w") as fh:
    json.dump({"hf_home": os.environ["HF_HOME"], "hub_cache": CACHE, "token_used": False,
               "retrieved": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "models": report}, fh, indent=1)
print("wrote", out_path)

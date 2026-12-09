"""REHAB-VERIFY: independent faithfulness audit of cam_rehab/common/camlive_c8db8c48a.

For every copied file listed in PROVENANCE.json: compute the git blob SHA-1 of the copy (git hash-object, computed here
in Python independently: sha1(b"blob %d\\0" + bytes)), ask git for the blob SHA at c8db8c48a:<source> via
`git rev-parse`, and compare both against PROVENANCE.json. Also list files in the copy directory not in PROVENANCE.
Writes JSON to argv[1].
"""
import hashlib, json, os, subprocess, sys
ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(ROOT, "../../../.."))  # research/continual_learning
COPY = os.path.join(RES, "cam_rehab/common/camlive_c8db8c48a")
prov = json.load(open(os.path.join(COPY, "PROVENANCE.json")))
rows = []
for f in prov["files"]:
    p = os.path.join(RES, f["copy"])
    data = open(p, "rb").read()
    mine = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    s256 = hashlib.sha256(data).hexdigest()
    try:
        git = subprocess.check_output(["git", "-C", RES, "rev-parse", f"c8db8c48a:{f['source']}"], text=True).strip()
    except subprocess.CalledProcessError as e:
        git = f"ERR {e}"
    # also byte compare against git show
    try:
        gbytes = subprocess.check_output(["git", "-C", RES, "show", f"c8db8c48a:{f['source']}"])
        bytes_equal = gbytes == data
    except subprocess.CalledProcessError:
        bytes_equal = None
    rows.append(dict(copy=f["copy"], source=f["source"], prov_blob=f["blob_sha1"], copy_blob=mine, git_blob=git,
                     prov_sha256_ok=(f.get("sha256") == s256), bytes_equal_git_show=bytes_equal,
                     verbatim_flag=f.get("verbatim"), all_match=(mine == git == f["blob_sha1"] and bytes_equal is True)))
listed = {os.path.normpath(os.path.join(RES, f["copy"])) for f in prov["files"]}
extra = []
for dp, _, fs in os.walk(COPY):
    for fn in fs:
        q = os.path.normpath(os.path.join(dp, fn))
        if q not in listed and not fn.endswith(".pyc") and fn != "PROVENANCE.json":
            extra.append(os.path.relpath(q, RES))
out = dict(n_files=len(rows), n_match=sum(r["all_match"] for r in rows), unlisted_files=extra, rows=rows)
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(out["n_files"], out["n_match"], extra)
for r in rows:
    if not r["all_match"]:
        print("MISMATCH", r)

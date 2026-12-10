"""Write evidence/archives/<name>/ARCHIVE.json for a tree archived by archive_tree.sh (re-checks every archive sha256)."""
import hashlib, json, os, sys
from pathlib import Path
tree, name, reason, out_root = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
A = Path(str(tree) + ".archives")
runs, total = [], 0
for done in sorted(A.glob("*.DONE")):
    r = done.name[:-5]
    z, m = A / f"{r}.tar.zst", A / f"{r}.MANIFEST.sha256"
    h = hashlib.sha256()
    with open(z, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    rec = (A / f"{r}.tar.zst.sha256").read_text().split()[0]
    assert h.hexdigest() == rec, r
    n = sum(1 for l in open(m) if l.strip())
    total += n
    runs.append({"run": r, "files": n, "manifest_sha256": hashlib.sha256(m.read_bytes()).hexdigest(),
                 "archive": f"{A.name}/{r}.tar.zst", "archive_sha256": rec, "archive_bytes": z.stat().st_size,
                 "archived_utc": done.read_text().strip()})
left = [d.name for d in tree.iterdir() if d.is_dir()]
assert not left, left
small = sum(m.stat().st_size for m in A.glob("*.MANIFEST.sha256")) < 2_000_000
d = {"schema": "crucible6/evidence-archive/v1", "tree": str(tree), "reason": reason,
     "procedure": "per run: sha256 manifest -> tar --sort=name | zstd -3 -> stream-verify every file against the manifest "
                  "(no missing, no extra, all equal) -> only then remove the original; loose top-level files untouched",
     "verified": "every run: missing=0 extra=0 mismatched=0; archive sha256 re-checked when this record was written",
     "manifests": ("committed here (zstd)" if small else
                   "kept beside the archives on disk (<run>.MANIFEST.sha256); integrity anchored by manifest_sha256 below"),
     "restore": f"mkdir -p {tree} && zstd -dc {A}/<run>.tar.zst | tar -xf - -C {tree} && (cd {tree} && sha256sum -c --quiet {A}/<run>.MANIFEST.sha256)",
     "runs": runs, "total_files": total}
od = out_root / name
od.mkdir(parents=True, exist_ok=True)
(od / "ARCHIVE.json").write_text(json.dumps(d, indent=1) + "\n")
if small:
    import subprocess
    for m in A.glob("*.MANIFEST.sha256"):
        subprocess.run(["zstd", "-19", "-q", "-f", "-o", str(od / (m.name + ".zst")), str(m)], check=True)
print(name, len(runs), "runs", total, "files", "manifests committed" if small else "manifests on disk")

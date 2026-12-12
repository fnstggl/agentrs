import hashlib, json, os, sys
from pathlib import Path
def tree_digest(root):
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_symlink(): h.update(f"L {rel} {os.readlink(p)}\n".encode())
        elif p.is_file(): h.update(f"F {rel} {p.stat().st_size} {hashlib.sha256(p.read_bytes()).hexdigest()}\n".encode())
    return h.hexdigest()
home = Path.home() / "swm" / "runs" / "slb"
for run in ("p3x_slb_full_m1", "p3x_slb_full_m2", "p3x_slb_full_m3"):
    base = home / run
    print(run, "exists", base.exists(), "tmp:", sorted(x.name for x in (base / "tmp").iterdir())[:5] if (base / "tmp").exists() else None)
    for meta in sorted(base.glob("snaps/*/w*.json")):
        info = json.loads(meta.read_text()); sd = meta.with_suffix("")
        d = tree_digest(sd) if sd.exists() else None
        st = json.loads((sd / "ckpt" / "state.json").read_text()) if (sd / "ckpt" / "state.json").exists() else {}
        lb = st.get("l2_block") or {}
        print(" ", meta.parent.name, meta.stem, "ok" if d == info["digest"] else "MISMATCH", info["digest"][:16], "n_ep", st.get("n_episodes"), "graded", len(lb.get("episodes") or []), "maxt", max([c["t"] for c in (lb.get("cases") or {}).values()] or [0]), "pending", len(lb.get("pending") or []), "notes" , (sd/"notes.md").exists())

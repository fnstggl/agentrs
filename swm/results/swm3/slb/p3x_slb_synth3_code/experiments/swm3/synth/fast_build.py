"""FAST LIVE CHECK, step 1 (host): frozen test snapshots that hold the OFFLINE study's 5-program ensembles.

For stream r1..r3 of `fix6_<scenario>_w0`: an empty R3P system of that scenario (the snapshot of one of this round's
zero-cost runs, with its suite, programs and segments removed) whose `synth` state is the five Haiku programs the
offline study synthesised from that stream's recorded serving cases (`_synth/programs/`), with the gate open
(n_min 0; the test arm sets synth_support_min=0): unanimous -> the system decides, split -> plurality, errors -> the
model. Written to <worktree>/_runs/p3x_slb_synth_fastsrc_<scenario>/snaps/R3P_r<i>/w0 with a fresh digest.
"""
import glob, hashlib, json, os, shutil, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
BASE = {"banking_l2": "p3x_slb_synth_fx2_banking_l2_s2", "retail_l1": "p3x_slb_synth_fx_retail_l1_s1"}


def tree_digest(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_symlink():
            h.update(f"L {rel} {os.readlink(p)}\n".encode())
        elif p.is_file():
            h.update(f"F {rel} {p.stat().st_size} {hashlib.sha256(p.read_bytes()).hexdigest()}\n".encode())
    return h.hexdigest()


for sc, base in BASE.items():
    for rep in (1, 2, 3):
        progs = sorted(glob.glob(str(ROOT / "_synth/programs" / f"{sc}__fix6_{sc}_w0_r{rep}__haiku__s[0-4].json")))
        ps = [json.loads(Path(f).read_text()) for f in progs]
        assert len(ps) == 5 and all(p.get("program") for p in ps), (sc, rep, len(ps))
        dest = ROOT / "_runs" / f"p3x_slb_synth_fastsrc_{sc}" / "snaps" / f"R3P_r{rep}" / "w0"
        shutil.rmtree(dest, ignore_errors=True)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(ROOT / "_runs" / base / "snaps" / "R3P_r1" / "w0", dest, symlinks=True)
        ck = dest / "ckpt" / "state.json"
        st = json.loads(ck.read_text())
        old = st["synth"]
        st["synth"] = {"opts": {**old["opts"], "n_min": 0, "support_min": 0}, "eps": [], "docs": {}, "seg_start": 0,
                       "segments": [], "last_synth": 0, "recent": [], "rounds": [], "cost_usd": 0.0, "calls": 0,
                       "tools": old.get("tools") or {}, "source": f"offline study, fix6_{sc}_w0/r{rep}",
                       "members": [{"seed": p["seed"], "src": p["program"], "ok": True, "stuck": 0,
                                    "offline_consistent": p["consistent"]} for p in ps]}
        ck.write_text(json.dumps(st))
        info = {"arm": "R3P", "rep": rep, "window": 0, "scenario": sc, "digest": tree_digest(dest),
                "taken": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "note": st["synth"]["source"]}
        (dest.parent / "w0.json").write_text(json.dumps(info, indent=1))
        print(sc, rep, [p["consistent"] for p in ps], info["digest"][:12])

"""Gated multi-cycle consolidation (CAM Reuse, Path A; design in experiments/pathA/gated/DESIGN.md).

Per world the eight ServiceLab features are split (rotated by world, so every feature takes every role equally
often): four LIFETIME objectives acted on one per block, two VALIDATION objectives (the only thing an acceptance gate
looks at) and two HELD-OUT objectives (final scientific evaluation only; never used for any decision). After block b
the world's records so far become grounded facts, the world's adapter continues training on them (the R2g/R6 recipe)
into a CANDIDATE; every candidate is evaluated on all eight features (validation, held-out, lifetime objectives seen
so far = retention, lifetime objectives not yet seen = pre-test); the arm's gate then decides whether the candidate
replaces the world's ACCEPTED adapter, which acts on the next block and initialises the next candidate.

Arms differ in two switches:
  --gate none|val          accept every candidate | accept iff its validation return >= the accepted adapter's
  --recipe replay|anchor|current
       replay   R6: all decision contexts so far + practice contexts, sampled uniformly (earlier contexts replayed)
       anchor   the same pool and sampling, plus a reverse-KL anchor to the accepted adapter on the earlier contexts
       current  only the current block's decision contexts and newly posed practice contexts (no replay)

Every GPU step takes a GPU from gpu_pool.py (shared with CAM Live). Steps are skipped when their output exists, so a
run resumes after interruption. Cycle 0 is identical for every arm (no earlier contexts, nothing accepted yet) and is
taken from --shared when given.

    python run_gated_lifetime.py --out DIR --arm NAME --gate val --recipe replay [--shared SHARED_DIR]
    python run_gated_lifetime.py --out SHARED_DIR --arm shared --cycles 1        (frozen eval + block 0 + cycle 0)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

from cam_reuse.envs.servicelab import FEATURES  # noqa: E402
from gpu_pool import run_on_gpu  # noqa: E402
from run_ornith_servicelab import parse_range  # noqa: E402

PY = "/workspace/cam-reuse/venvs/cam-reuse/bin/python"
ENV = dict(os.environ, HF_HOME="/workspace/cam-reuse/hf_home", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="8",
           PYTHONUNBUFFERED="1", CAM_LIVE_HOME="/workspace/cam-reuse/cam_live_home",
           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
CWD = str(HERE.parent)
N_LIFE, N_VAL, N_HELD = 4, 2, 2


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def split(w: int):
    """Feature roles for world w: rotate the eight features by w; 4 lifetime (in order), 2 validation, 2 held-out."""
    f = list(FEATURES)
    r = f[w % 8:] + f[:w % 8]
    return r[:N_LIFE], r[N_LIFE:N_LIFE + N_VAL], r[N_LIFE + N_VAL:]


def role(w: int, feat: str) -> str:
    L, V, H = split(w)
    return f"L{L.index(feat)}" if feat in L else "V" if feat in V else "H"


def finished(d: Path) -> bool:
    try:
        return "finished" in json.load(open(d / "run.json"))
    except (OSError, ValueError):
        return False


def gpu(argv, logf: Path, retries: int = 1):
    for k in range(retries + 1):
        rc = run_on_gpu([str(x) for x in argv], logf, ENV, CWD)
        if rc == 0:
            return
        log(f"step failed (rc {rc}, attempt {k + 1}): {' '.join(map(str, argv[:3]))} - see {logf}")
    raise SystemExit(f"failed: {argv[:3]} (see {logf})")


def run_jobs(jobs, out: Path, logf: Path, seed: int, chunk: int = 16):
    if finished(out):
        return
    if out.exists():
        subprocess.run(["rm", "-rf", str(out)], check=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    jf = out.parent / f"{out.name}.jobs.json"
    json.dump(jobs, open(jf, "w"), indent=0)
    for k, ch in enumerate((chunk, chunk // 2)):
        rc = run_on_gpu([PY, "scripts/servicelab_jobs.py", "--jobs", str(jf), "--out", str(out), "--seed", str(seed),
                         "--chunk", str(ch)], logf, ENV, CWD)
        if rc == 0 and finished(out):
            return
        log(f"jobs failed (rc {rc}) chunk {ch}: {out}")
        subprocess.run(["rm", "-rf", str(out)], check=True)
    raise SystemExit(f"failed: {out}")


def eval_jobs(worlds, adapter_of, reps, tag, roles=None):
    """Every feature of every world (or only those whose role is in roles), reps replicates;
    adapter_of: {w: dir or None}."""
    jobs = []
    for w in worlds:
        for f in FEATURES:
            if roles and role(w, f)[0] not in roles:
                continue
            for r in range(reps):
                jobs.append({"world": w, "feature": f, "rep": r, "adapter": adapter_of.get(w), "index": 0,
                             "tag": tag, "role": role(w, f)})
    return jobs


def summaries(d: Path):
    return [json.loads(l) for l in open(d / "summaries.jsonl")]


def val_score(rows, w):
    """Mean verified return over the world's validation episodes (and invalid share, reported)."""
    v = [r for r in rows if r["world"] == w and json.loads(r["extra"]["tag"]).get("role") == "V"]
    return mean(r["verified_return"] for r in v) if v else float("nan"), len(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--gate", default="none", choices=["none", "val"])
    ap.add_argument("--recipe", default="replay", choices=["replay", "anchor", "current"])
    ap.add_argument("--anchor-beta", type=float, default=1.0)
    ap.add_argument("--worlds", default="0-7")
    ap.add_argument("--cycles", type=int, default=N_LIFE)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--final-reps", type=int, default=3)
    ap.add_argument("--facts-tokens", type=int, default=2048)
    ap.add_argument("--shared", default="")
    ap.add_argument("--cycle-roles", default="VH", help="feature roles evaluated after every cycle (L = lifetime "
                    "features; all roles are evaluated in the final evaluation)")
    ap.add_argument("--probe", action="store_true", help="capability probe on the final accepted adapters")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    worlds = parse_range(a.worlds)
    shared = Path(a.shared) if a.shared else None
    cfg = {"kind": "gated_lifetime", "arm": a.arm, "gate": a.gate, "recipe": a.recipe, "anchor_beta": a.anchor_beta,
           "worlds": worlds, "cycles": a.cycles, "steps": a.steps, "lr": a.lr, "reps": a.reps,
           "final_reps": a.final_reps, "facts_tokens": a.facts_tokens, "shared": a.shared,
           "splits": {w: dict(zip(("lifetime", "validation", "heldout"), split(w))) for w in worlds}}
    st_path = out / "state.json"
    st = json.load(open(st_path)) if st_path.exists() else {"config": cfg, "accepted": {str(w): None for w in worlds},
                                                             "accepted_eval": {str(w): "frozen" for w in worlds},
                                                             "decisions": {}, "cycles_done": 0}
    st["config"] = cfg

    def save():
        json.dump(st, open(st_path, "w"), indent=1)

    if shared and shared != out:                                # cycle 0 + frozen evaluation from the shared run
        for name in ("eval_frozen", "act_b0", "raw_c0.json", "facts_c0.json", "practice_c0.jsonl", "cand_c0",
                     "eval_c0"):
            src, dst = shared / name, out / name
            if src.exists() and not dst.exists():
                dst.symlink_to(src.resolve())
    # ---- frozen Ornith on every feature (the reference every arm is compared with)
    run_jobs(eval_jobs(worlds, {}, a.reps, "eval:frozen"), out / "eval_frozen", out / "eval_frozen.log", seed=900)
    evals = {"frozen": summaries(out / "eval_frozen")}
    for b in range(a.cycles):
        log(f"{a.arm}: cycle {b}")
        acc = {int(w): d for w, d in st["accepted"].items()}
        # 1. act on lifetime objective b with the accepted adapters (frozen where none accepted yet)
        act = out / f"act_b{b}"
        run_jobs([{"world": w, "feature": split(w)[0][b], "rep": 0, "adapter": acc[w], "index": b,
                   "tag": f"act:b{b}", "role": f"L{b}"} for w in worlds], act, out / f"act_b{b}.log", seed=b)
        # 2. records so far -> facts (frozen extractor), practice contexts
        raw, facts, prac = out / f"raw_c{b}.json", out / f"facts_c{b}.json", out / f"practice_c{b}.jsonl"
        rounds = [str(out / f"act_b{k}" / "rounds.jsonl") for k in range(b + 1)]
        if not raw.exists():
            subprocess.run([PY, "scripts/build_raw_experience.py", "--rounds", *rounds, "--features", "all", "--out",
                            str(raw)], cwd=CWD, check=True, env=ENV, stdout=subprocess.DEVNULL)
        if not facts.exists():
            gpu([PY, "scripts/extract_facts.py", "--raw", raw, "--out", facts, "--max-new-tokens", a.facts_tokens],
                out / f"facts_c{b}.log")
        if not prac.exists():
            subprocess.run([PY, "scripts/practice_contexts.py", "--raw", str(raw), "--out", str(prac), "--repeat", "3"],
                           cwd=CWD, check=True, env=ENV, stdout=subprocess.DEVNULL)
        # practice contexts posed for components first seen in this block (the rest are earlier contexts)
        prev_prac = set()
        if b > 0:
            prev_prac = {(r["world"], r["feature"]) for l in open(out / f"practice_c{b - 1}.jsonl")
                         for r in [json.loads(l)]}
        new_prac = out / f"practice_new_c{b}.jsonl"
        with open(new_prac, "w") as fh:
            for l in open(prac):
                r = json.loads(l)
                if (r["world"], r["feature"]) not in prev_prac:
                    fh.write(l)
        cur = [str(act / "deploy.jsonl"), str(new_prac)]
        earlier = [str(out / f"act_b{k}" / "deploy.jsonl") for k in range(b)] + \
                  ([str(out / f"practice_c{b - 1}.jsonl")] if b > 0 else [])
        # 3. candidates: every world continues its accepted adapter
        cand = out / f"cand_c{b}"
        threads, errors = [], []

        def consolidate(w):
            d = cand / f"w{w}"
            if (d / "meta.json").exists():
                return
            argv = [PY, "scripts/oel_consolidate.py", "--experience", str(facts), "--world", str(w), "--out", str(d),
                    "--steps", str(a.steps), "--lr", str(a.lr), "--kl-mode", "tail", "--seed", str(100 + b)]
            if a.recipe == "current":
                argv += ["--deploy", *cur]
            elif a.recipe == "replay" or not earlier:
                argv += ["--deploy", *cur, *earlier]
            else:                                              # anchor: same pool, earlier contexts flagged
                argv += ["--deploy", *cur, "--replay", *earlier, "--replay-frac", "-1", "--anchor",
                         acc[w] or "base", "--anchor-beta", str(a.anchor_beta)]
            if acc[w]:
                argv += ["--init-adapter", acc[w]]
            try:
                gpu(argv, out / f"cand_c{b}_w{w}.log")
            except SystemExit as e:
                errors.append(str(e))

        for w in worlds:
            t = threading.Thread(target=consolidate, args=(w,))
            t.start()
            threads.append(t)
            time.sleep(2)
        for t in threads:
            t.join()
        if errors:
            raise SystemExit("; ".join(errors))
        # 4. evaluate every candidate on every feature
        ev = out / f"eval_c{b}"
        run_jobs(eval_jobs(worlds, {w: str(cand / f"w{w}") for w in worlds}, a.reps, f"eval:c{b}",
                           roles=a.cycle_roles), ev,
                 out / f"eval_c{b}.log", seed=500 + b)
        evals[f"c{b}"] = summaries(ev)
        # 5. gate (validation objectives only)
        dec = {}
        for w in worlds:
            prev_name = st["accepted_eval"][str(w)]
            prev_rows = evals.get(prev_name) or summaries(out / ("eval_frozen" if prev_name == "frozen"
                                                                else f"eval_{prev_name}"))
            c_val, n = val_score(evals[f"c{b}"], w)
            p_val, _ = val_score(prev_rows, w)
            would = c_val >= p_val
            accept = would if a.gate == "val" else True
            dec[str(w)] = {"cand_val": c_val, "prev_val": p_val, "prev": prev_name, "n_val": n,
                           "gate_would_accept": would, "accepted": accept}
            if accept:
                st["accepted"][str(w)] = str(cand / f"w{w}")
                st["accepted_eval"][str(w)] = f"c{b}"
        st["decisions"][str(b)] = dec
        st["cycles_done"] = b + 1
        save()
        log(f"{a.arm}: cycle {b} accepted {sum(d['accepted'] for d in dec.values())}/{len(dec)} "
            f"(gate would accept {sum(d['gate_would_accept'] for d in dec.values())})")
    # ---- final evaluation of the accepted adapters (fresh seeds, more replicates): the scientific comparison
    if a.cycles == N_LIFE:
        acc = {int(w): d for w, d in st["accepted"].items()}
        run_jobs(eval_jobs(worlds, acc, a.final_reps, "eval:final"), out / "eval_final", out / "eval_final.log",
                 seed=777)
        if a.probe and not (out / "probe.json").exists():
            dirs = ",".join(d for d in acc.values() if d)
            if dirs:
                gpu([PY, "scripts/capability_probe.py", "--adapters", f"{a.arm}={dirs}", "--out", out / "probe.json"],
                    out / "probe.log")
    st["finished"] = time.time()
    save()
    log(f"{a.arm}: DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

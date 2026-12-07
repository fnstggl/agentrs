"""E12/v2 procedure: M3 PPO training runs resume reproducibly after SIGKILL (R2 crash resume of m3_pilot train).

Each unit is a training run (`scripts/m3_pilot.py train`, F2 L1i-r, recorded 1,024-world training pool, no-channel
arm), executed as separate OS processes under a fixed taskset (the unit's CPU set):

1. a REFERENCE execution runs uninterrupted into its own directory;
2. an INTERRUPTED execution runs the identical command line, with the identical environment apart from the kill
   variable CRUCIBLE6_E12V2_KILL, into a second directory. It is SIGKILLed per a preregistered kill plan and then
   re-invoked until it completes:
   * external kills: the orchestrator watches curve.jsonl and kills at a hash-chosen target update plus a
     hash-chosen 0-3 s delay;
   * internal kills: the job kills itself at a write-protocol stage (scripts/m3_killhook.py);
3. every compared file is checked byte for byte against the reference (scripts/m3_resume.py names them).

Negative controls run on copies of a directory that was killed right after its second commit record. Criteria are in
crucible6/evidence/PROCEDURES.md (E12/v2).
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .. import rng
from . import provenance as P
from .common import Context, criterion, jsonl_write

VERSION = "E12/v2"
KILL_ENV = "CRUCIBLE6_E12V2_KILL"
INTERNAL_KINDS = ("mid_update", "curve_partial", "curve_synced", "ckpt_partial", "ckpt_renamed", "ckpt_committed",
                  "resume_loaded")
FAMILY, LEVEL, ARM = "F2_assay_novice", "L1i-r", "nochannel"
SCRIPTS = P.C6_DIR / "scripts"
UNCOMPARED = ("train.log", "timing.jsonl", "SHA256SUMS")
ASIDE = "aside"
DP_XLA = "--xla_force_host_platform_device_count=4 --xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2"
TYPES = {   # unit types (proposal 3302e051b section 4)
    "A": {"devices": 4, "width": 8, "count_bonus": False, "updates": 160, "chunk": 10, "ckpt_every": 20},
    "B": {"devices": 1, "width": 4, "count_bonus": False, "updates": 80, "chunk": 10, "ckpt_every": 10},
    "C": {"devices": 4, "width": 8, "count_bonus": True, "updates": 160, "chunk": 10, "ckpt_every": 20},
}
LANES8 = ("24-31", "32-39", "80-87", "88-95")
LANES4 = ("48-51", "52-55")
FULL = {"counts": {"A": 5, "B": 4, "C": 3}, "seed_base": 12_000, "scale_updates": 1.0,
        "c6": ("A", "B", "C"), "controls": ("A", "B")}
PILOT = {"counts": {"A": 1, "B": 1, "C": 1}, "seed_base": 19_000, "scale_updates": 0.5,
         "c6": ("A",), "controls": ("A", "B")}
QUICK = {"counts": {"A": 1, "B": 1}, "seed_base": 19_500, "scale_updates": 0.125, "c6": (), "controls": ("B",)}
PLANS = {"full": FULL, "pilot": PILOT, "quick": QUICK}


def u(seed: int, k: int) -> float:
    """Preregistered uniform in [0, 1): hash4(seed, 0, STREAM_LEARNER, 20_000_000 + k) / 2**32."""
    return int(rng.hash4(np, np.uint32(seed & 0xFFFFFFFF), np.int64(0), rng.STREAM_LEARNER,
                         np.uint32(20_000_000 + k))) / 4294967296.0


# ------------------------------------------------------------------------------------------------ the plan
def unit_specs(plan: dict) -> list:
    units = []
    for t, n in plan["counts"].items():
        for i in range(n):
            spec = dict(TYPES[t])
            spec["updates"] = max(2 * spec["ckpt_every"], int(round(spec["updates"] * plan["scale_updates"]
                                                                    / spec["ckpt_every"])) * spec["ckpt_every"])
            spec.update(type=t, index=i, name=f"{t}{i}", seed=plan["seed_base"] + len(units))
            units.append(spec)
    return units


def kill_plans(units: list) -> None:
    """2 kills per run (one external, one internal, hash-chosen order) plus a third of hash-chosen kind in about half
    the runs. Internal kinds are assigned round-robin over all runs' internal slots in INTERNAL_KINDS order, with
    resume_loaded never in a run's first slot (it fires only in a re-invoked process)."""
    queue = []
    for un in units:
        s = un["seed"]
        n = 2 + int(u(s, 0) * 2)
        kinds = ["external", "internal"] if u(s, 1) < 0.5 else ["internal", "external"]
        if n == 3:
            kinds.append("external" if u(s, 2) < 0.5 else "internal")
        un["kills"] = [{"mode": k, "pos": round(u(s, 10 + j), 6), "part": round(u(s, 40 + j), 6),
                        "delay_s": round(3.0 * u(s, 20 + j), 4)} for j, k in enumerate(kinds)]
        queue += [(un["name"], j) for j, k in enumerate(kinds) if k == "internal"]
    by_name = {un["name"]: un for un in units}
    nxt, pending = 0, []
    for name, j in queue:
        if j == 0 and INTERNAL_KINDS[nxt % len(INTERNAL_KINDS)] == "resume_loaded":
            pending.append((name, j))                               # resume_loaded waits for an eligible slot
            continue
        by_name[name]["kills"][j]["stage"] = INTERNAL_KINDS[nxt % len(INTERNAL_KINDS)]
        nxt += 1
        while pending and INTERNAL_KINDS[nxt % len(INTERNAL_KINDS)] != "resume_loaded":
            pn, pj = pending.pop(0)
            by_name[pn]["kills"][pj]["stage"] = INTERNAL_KINDS[nxt % len(INTERNAL_KINDS)]
            nxt += 1
    for pn, pj in pending:                                          # leftovers take the next non-resume kind
        k = INTERNAL_KINDS[nxt % len(INTERNAL_KINDS)]
        if k == "resume_loaded":
            nxt += 1
            k = INTERNAL_KINDS[nxt % len(INTERNAL_KINDS)]
        by_name[pn]["kills"][pj]["stage"] = k
        nxt += 1


def lanes(units: list, plan: dict) -> dict:
    """Static CPU-set assignment: DP units over the 8-CPU lanes, B units over the 4-CPU lanes, round-robin; extra
    references (C6) and negative controls appended to lanes, the C6 reference on a DIFFERENT lane of the same width."""
    l8 = {c: [] for c in LANES8}
    l4 = {c: [] for c in LANES4}
    i8 = i4 = 0
    for un in units:
        if un["width"] == 8:
            un["cpus"] = LANES8[i8 % len(LANES8)]
            i8 += 1
            l8[un["cpus"]].append(("run", un["name"]))
        else:
            un["cpus"] = LANES4[i4 % len(LANES4)]
            i4 += 1
            l4[un["cpus"]].append(("run", un["name"]))
    first = {}
    for un in units:
        first.setdefault(un["type"], un)
    for t in plan["controls"]:
        un = [x for x in units if x["type"] == t]
        un = un[1] if len(un) > 1 else un[0]
        (l8 if un["width"] == 8 else l4)[un["cpus"]].append(("controls", un["name"]))
    for t in plan["c6"]:
        un = first[t]
        pool = LANES8 if un["width"] == 8 else LANES4
        other = pool[(pool.index(un["cpus"]) + 1) % len(pool)]
        (l8 if un["width"] == 8 else l4)[other].append(("c6", un["name"]))
        un["c6_cpus"] = other
    return {**l8, **l4}


# ------------------------------------------------------------------------------------------------ one job
def command(un: dict, out: Path, override: dict | None = None) -> tuple[list, dict]:
    o = dict(un, **(override or {}))
    cmd = ["taskset", "-c", o["cpus"], sys.executable, str(SCRIPTS / "m3_pilot.py"), "train", "--family", FAMILY,
           "--level", LEVEL, "--arm", ARM, "--seed", str(o["seed"]), "--updates", str(o["updates"]),
           "--chunk", str(o["chunk"]), "--ckpt-every", str(o["ckpt_every"]), "--devices", str(o["devices"]),
           "--out", str(out)]
    if o["count_bonus"]:
        cmd.append("--count-bonus")
    if o.get("n_train_worlds"):
        cmd += ["--n-train-worlds", str(o["n_train_worlds"])]
    env = {k: v for k, v in os.environ.items() if k not in (KILL_ENV, "XLA_FLAGS", "OMP_NUM_THREADS")}
    env.update(PYTHONPATH=f"{P.C6_DIR / 'src'}:{SCRIPTS}", JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="",
               OMP_NUM_THREADS="2")
    xla = o.get("xla_flags", DP_XLA if o["devices"] > 1 else None)
    if xla:
        env["XLA_FLAGS"] = xla
    return cmd, env


def _curve_rows(d: Path) -> int:
    p = d / "curve.jsonl"
    return p.read_bytes().count(b"\n") if p.exists() else 0


def _committed(d: Path) -> int:
    p = d / "checkpoints.jsonl"
    if not p.exists():
        return 0
    best = 0
    for ln in p.read_bytes().split(b"\n")[:-1]:
        try:
            best = max(best, int(json.loads(ln)["u"]))
        except Exception:                                # noqa: BLE001
            pass
    return best


def _started(d: Path, pid: int) -> bool:
    """The process has passed its resume / restart point (it truncated any stale curve tail)."""
    p = d / "timing.jsonl"
    if not p.exists():
        return False
    for ln in p.read_bytes().split(b"\n")[:-1]:
        try:
            r = json.loads(ln)
        except Exception:                                # noqa: BLE001
            continue
        if r.get("pid") == pid and r.get("event") in ("started", "resumed"):
            return True
    return False


def _run(cmd, env, cwd, log_path: Path, timeout=7200) -> dict:
    t0 = time.time()
    with open(log_path, "ab") as lf:
        r = subprocess.run(cmd, env=env, cwd=cwd, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout)
    return {"returncode": r.returncode, "wall_s": round(time.time() - t0, 2)}


def kill_spec(k: dict, un: dict, d: Path) -> str:
    """The internal kill variable for this attempt, from the work REMAINING after the newest committed checkpoint."""
    start = _committed(d)
    rem = un["updates"] - start
    ch, ck = un["chunk"], un["ckpt_every"]
    st, pos = k["stage"], k["pos"]
    if st == "mid_update":
        occ = rem // ch
        kk = min(max(occ, 1), 4 + int(pos * max(0, int(0.9 * occ) - 4)))
    elif st in ("curve_partial", "curve_synced"):
        kk = 1 + int(pos * max(1, int(0.9 * (rem // ch))))
    elif st == "ckpt_partial":
        kk = 1 + int(pos * max(1, int(0.9 * 2 * (rem // ck))))
    elif st in ("ckpt_renamed", "ckpt_committed"):
        kk = 1 + int(pos * max(1, int(0.9 * (rem // ck))))
    else:                                                # resume_loaded
        kk = 1
    return f"{st}:{kk}:{k['part']:.4f}"


def interrupted(un: dict, base: Path, logs: Path) -> dict:
    d = base / "int"
    cmd, env = command(un, d)
    out = {"attempts": []}
    for k in un["kills"]:
        att = {"kill": dict(k), "committed_before": _committed(d), "curve_rows_before": _curve_rows(d)}
        e = dict(env)
        t0 = time.time()
        if k["mode"] == "internal":
            e[KILL_ENV] = kill_spec(k, un, d)
            att["kill_env"] = e[KILL_ENV]
            r = _run(cmd, e, P.C6_DIR, logs / "int.stdout")
            rc = r["returncode"]
        else:
            c = att["committed_before"]                     # at least one chunk before the end (delay <= 3 s)
            target = max(c + 1, min(un["updates"] - un["chunk"], c + max(1, int(k["pos"] * (un["updates"] - c)))))
            att["target_update"] = target
            with open(logs / "int.stdout", "ab") as lf:
                p = subprocess.Popen(cmd, env=e, cwd=P.C6_DIR, stdout=lf, stderr=subprocess.STDOUT)
                while p.poll() is None and not _started(d, p.pid):   # stale tails are truncated first
                    time.sleep(0.05)
                while p.poll() is None and _curve_rows(d) < target:
                    time.sleep(0.05)
                if p.poll() is None:
                    time.sleep(k["delay_s"])
                    att["curve_rows_at_kill"] = _curve_rows(d)
                    p.send_signal(signal.SIGKILL)
                rc = p.wait(timeout=7200)
        att["returncode"] = rc
        att["wall_s"] = round(time.time() - t0, 2)
        att["committed_after"] = _committed(d)
        att["curve_rows_after"] = _curve_rows(d)
        att["landed"] = rc == -signal.SIGKILL and not (d / "complete.json").exists()
        att["completed_anyway"] = rc == 0
        out["attempts"].append(att)
    out["final_attempts"] = []
    for _ in range(4):
        if (d / "complete.json").exists():
            break
        out["final_attempts"].append(_run(cmd, env, P.C6_DIR, logs / "int.stdout"))
    out["complete"] = (d / "complete.json").exists()
    return out


# ------------------------------------------------------------------------------------------------ comparisons
def compared(d: Path) -> list:
    return sorted(p.name for p in d.iterdir() if p.is_file() and p.name not in UNCOMPARED) if d.is_dir() else []


def compare(ref: Path, run: Path, stop: int) -> dict:
    a, b = compared(ref), compared(run)
    diff = [n for n in sorted(set(a) & set(b)) if (ref / n).read_bytes() != (run / n).read_bytes()]
    final = f"state_{stop:05d}.msgpack"
    res = {"files_ref": len(a), "files_run": len(b), "only_ref": sorted(set(a) - set(b)),
           "only_run": sorted(set(b) - set(a)), "differ": diff,
           "c2_final_state": all(n in a and n in b and n not in diff for n in (final, "final.msgpack")),
           "c3_curve": "curve.jsonl" in a and "curve.jsonl" in b and "curve.jsonl" not in diff,
           "c4_all_files": a == b and not diff}
    # abandoned curve rows must equal the reference's rows at the same update; a trailing fragment must be a prefix
    ref_rows = {}
    for ln in (ref / "curve.jsonl").read_bytes().split(b"\n")[:-1] if (ref / "curve.jsonl").exists() else []:
        ref_rows[int(json.loads(ln)["update"])] = ln
    n_rows, bad = 0, []
    aside = run / ASIDE
    for p in sorted(aside.glob("*-curve.jsonl")) if aside.is_dir() else []:
        parts = p.read_bytes().split(b"\n")
        for i, ln in enumerate(parts):
            if not ln:
                continue
            if i == len(parts) - 1:                      # fragment without newline
                if not any(x.startswith(ln) for x in ref_rows.values()):
                    bad.append(f"{p.name}: fragment not a prefix of a reference row")
                continue
            n_rows += 1
            try:
                upd = int(json.loads(ln)["update"])
                if ref_rows.get(upd) != ln:
                    bad.append(f"{p.name}: row {upd} differs")
            except Exception:                            # noqa: BLE001
                bad.append(f"{p.name}: unreadable complete row")
    res.update(abandoned_rows=n_rows, abandoned_bad=bad[:10], c3_abandoned_ok=not bad,
               aside_files=sorted(x.name for x in aside.iterdir()) if aside.is_dir() else [])
    return res


def tree_sha(d: Path) -> str:
    return P.tree_digest(d)["sha256"] if d.exists() else ""


# ------------------------------------------------------------------------------------------------ tasks
def task_run(un: dict, raw: Path) -> dict:
    base = raw / "units" / un["name"]
    logs = base / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    cmd, env = command(un, base / "ref")
    out = {"unit": {k: v for k, v in un.items() if k != "kills"}, "plan": un["kills"],
           "command_ref": " ".join(cmd), "env_keys_set": sorted(k for k in env if k in (
               "XLA_FLAGS", "OMP_NUM_THREADS", "JAX_PLATFORMS", "CUDA_VISIBLE_DEVICES"))}
    out["reference"] = _run(cmd, env, P.C6_DIR, logs / "ref.stdout")
    out["interrupted"] = interrupted(un, base, logs)
    out["compare"] = compare(base / "ref", base / "int", un["updates"])
    return out


def task_c6(un: dict, raw: Path) -> dict:
    base = raw / "units" / un["name"]
    o = dict(un, cpus=un["c6_cpus"])
    cmd, env = command(o, base / "ref2")
    r = _run(cmd, env, P.C6_DIR, base / "logs" / "ref2.stdout")
    return {"unit": un["name"], "cpus": un["c6_cpus"], "run": r}


def task_controls(un: dict, raw: Path) -> dict:
    base = raw / "units" / un["name"] / "controls"
    logs = base / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    src = base / "base"
    cmd, env = command(un, src)
    e = dict(env, **{KILL_ENV: "ckpt_committed:2:0.5"})
    r0 = _run(cmd, e, P.C6_DIR, logs / "base.stdout")
    res = {"unit": un["name"], "base": dict(r0, committed=_committed(src)), "detect": {}, "refuse": {}}
    s = un["seed"]
    last = _committed(src)
    for j, kind in enumerate(("truncate", "flip", "torn")):
        d = base / kind
        shutil.copytree(src, d)
        st = d / f"state_{last:05d}.msgpack"
        if kind == "truncate":
            b = st.read_bytes()
            st.write_bytes(b[: int(len(b) * (0.05 + 0.9 * u(s, 60 + j)))])
        elif kind == "flip":
            b = bytearray(st.read_bytes())
            i = int(len(b) * u(s, 70 + j))
            b[i] ^= 1 << int(8 * u(s, 80 + j))
            st.write_bytes(bytes(b))
        else:
            c = d / "checkpoints.jsonl"
            b = c.read_bytes()
            lines = b.split(b"\n")
            cut = 1 + int((len(lines[-2]) - 1) * u(s, 90 + j))        # keep a strict, non-empty prefix of the line
            c.write_bytes(b"\n".join(lines[:-2]) + b"\n" + lines[-2][:cut])
        cmd_k, env_k = command(un, d)
        rr = _run(cmd_k, env_k, P.C6_DIR, logs / f"{kind}.stdout")
        tl = (d / "train.log").read_text() if (d / "train.log").exists() else ""
        res["detect"][kind] = dict(rr, complete=(d / "complete.json").exists(),
                                   refused_logged=("records not kept (torn or refused)" in tl) if kind == "torn"
                                   else (f"state_{last:05d}.msgpack fails verification" in tl and "REFUSED" in tl),
                                   resumed_from=_resumed_from(tl), expected_resume=last - un["ckpt_every"])
    variants = {"seed": {"seed": un["seed"] + 1}, "count_bonus": {"count_bonus": not un["count_bonus"]},
                "devices": ({"devices": 1, "xla_flags": None} if un["devices"] > 1 else
                            {"devices": 4, "xla_flags": DP_XLA}),
                "pool": {"n_train_worlds": 512},
                "xla_flags": {"xla_flags": ((DP_XLA if un["devices"] > 1 else "") +
                                            " --xla_cpu_multi_thread_eigen=false").strip()}}
    for kind, ov in variants.items():
        d = base / f"refuse-{kind}"
        shutil.copytree(src, d)
        before = tree_sha(d)
        cmd_k, env_k = command(un, d, ov)
        rr = _run(cmd_k, env_k, P.C6_DIR, logs / f"refuse-{kind}.stdout")
        out_text = (logs / f"refuse-{kind}.stdout").read_text(errors="replace")
        res["refuse"][kind] = dict(rr, override={k: v for k, v in ov.items()}, unchanged=tree_sha(d) == before,
                                   reason_logged="REFUSED: identity differs" in out_text)
    return res


def _resumed_from(log: str):
    import re
    m = re.findall(r"RESUME from the committed checkpoint u=(\d+)", log)
    return int(m[-1]) if m else None


# ------------------------------------------------------------------------------------------------ the procedure
def check_prerequisites(pilot: bool) -> str | None:
    if not (SCRIPTS / "m3_resume.py").exists() or not (SCRIPTS / "m3_killhook.py").exists():
        return "scripts/m3_resume.py / m3_killhook.py (R2) missing"
    return None


def run(ctx: Context) -> dict:
    plan = PLANS[ctx.scale]
    units = unit_specs(plan)
    kill_plans(units)
    lane_tasks = lanes(units, plan)
    by = {un["name"]: un for un in units}
    raw = Path(ctx.raw_dir)
    P.write_json(raw / "plan.json", {"units": units, "lanes": lane_tasks, "plan": plan})
    ctx.log(f"E12/v2: {len(units)} units, {sum(len(un['kills']) for un in units)} planned kills, "
            f"{len([1 for v in lane_tasks.values() if v])} lanes")

    def lane(item):
        cpus, tasks = item
        done = []
        for kind, name in tasks:
            t0 = time.time()
            try:
                fn = {"run": task_run, "c6": task_c6, "controls": task_controls}[kind]
                r = fn(by[name], raw)
            except Exception:                            # noqa: BLE001 - a failed unit is reported, not dropped
                import traceback
                r = {"error": traceback.format_exc()}
            r.update(task=kind, name=name, lane=cpus, task_wall_s=round(time.time() - t0, 1))
            ctx.log(f"  lane {cpus}: {kind} {name} done in {time.time() - t0:.0f} s")
            done.append(r)
        return done

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=len(lane_tasks)) as ex:
        res = [r for lst in ex.map(lane, list(lane_tasks.items())) for r in lst]
    ctx.log(f"E12/v2: all lanes done in {time.time() - t0:.0f} s")
    failures = [r for r in res if "error" in r]
    runs = [r for r in res if r["task"] == "run" and "error" not in r]
    c6 = [r for r in res if r["task"] == "c6" and "error" not in r]
    ctrl = [r for r in res if r["task"] == "controls" and "error" not in r]
    # C6 and controls compare against the unit's reference
    for r in c6:
        un = by[r["unit"]]
        r["compare"] = compare(raw / "units" / un["name"] / "ref", raw / "units" / un["name"] / "ref2", un["updates"])
    for r in ctrl:
        un = by[r["unit"]]
        for kind in r["detect"]:
            r["detect"][kind]["compare"] = compare(raw / "units" / un["name"] / "ref",
                                                   raw / "units" / un["name"] / "controls" / kind, un["updates"])
    jsonl_write(ctx.path("runs.jsonl"), runs)
    jsonl_write(ctx.path("c6.jsonl"), c6)
    jsonl_write(ctx.path("controls.jsonl"), ctrl)
    jsonl_write(ctx.path("failures.jsonl"), failures)
    atts = [a for r in runs for a in r["interrupted"]["attempts"]]
    landed = [a for a in atts if a["landed"]]
    ext = sum(1 for a in landed if a["kill"]["mode"] == "external")
    intl = sum(1 for a in landed if a["kill"]["mode"] == "internal")
    by_kind = {kk: sum(1 for a in landed if a["kill"].get("stage") == kk) for kk in INTERNAL_KINDS}
    n, expect = len(runs), len(units)
    full = ctx.scale == "full"
    mins = {"runs": 12, "landed": 24, "external": 8, "internal": 12, "each_internal_kind": 2} if full else \
        {"runs": expect, "landed": expect, "external": 0, "internal": 0, "each_internal_kind": 0}
    every_landed = all(any(a["landed"] for a in r["interrupted"]["attempts"]) for r in runs)
    complete = sum(1 for r in runs if r["interrupted"]["complete"] and r["reference"]["returncode"] == 0)

    def cnt(key):
        return sum(1 for r in runs if r["compare"][key])
    det = [(r["unit"], k, v) for r in ctrl for k, v in r["detect"].items()]
    det_ok = sum(1 for _, k, v in det if v["returncode"] == 0 and v["complete"] and v["refused_logged"]
                 and v["resumed_from"] == v["expected_resume"] and v["compare"]["c4_all_files"])
    ref_ = [(r["unit"], k, v) for r in ctrl for k, v in r["refuse"].items()]
    ref_ok = sum(1 for _, k, v in ref_ if v["returncode"] == 3 and v["unchanged"] and v["reason_logged"])
    n_det, n_ref = 3 * len(plan["controls"]), 5 * len(plan["controls"])
    c6_ok = sum(1 for r in c6 if r["run"]["returncode"] == 0 and r["compare"]["c4_all_files"])
    criteria = [
        criterion("E12.C1", "units, landed kills (SIGKILL before complete.json) and completion",
                  mins, {"runs": n, "planned_kills": len(atts), "landed": len(landed), "external": ext,
                         "internal": intl, "by_internal_kind": by_kind, "every_run_landed": every_landed,
                         "complete": complete, "failed_tasks": len(failures)},
                  n == expect and n >= mins["runs"] and every_landed and len(landed) >= mins["landed"] and
                  ext >= mins["external"] and intl >= mins["internal"] and
                  min(by_kind.values()) >= mins["each_internal_kind"] and complete == expect and not failures),
        criterion("E12.C2", "final full-carry state file and final.msgpack byte-identical to the reference",
                  f"{expect}/{expect}", f"{cnt('c2_final_state')}/{n}", cnt("c2_final_state") == expect),
        criterion("E12.C3", "curve.jsonl byte-identical; every abandoned row equals the reference's row",
                  f"{expect}/{expect}", f"{sum(1 for r in runs if r['compare']['c3_curve'] and r['compare']['c3_abandoned_ok'])}/{n}",
                  sum(1 for r in runs if r["compare"]["c3_curve"] and r["compare"]["c3_abandoned_ok"]) == expect),
        criterion("E12.C4", "every compared file byte-identical, same file set, nothing missing",
                  f"{expect}/{expect}", f"{cnt('c4_all_files')}/{n}", cnt("c4_all_files") == expect),
        criterion("E12.C5", "negative controls: (a)-(c) detected, refused, set aside, fall back, complete equal to the "
                            "reference; (d)-(h) refused (exit 3) before any write",
                  {"detect": n_det, "refuse": n_ref}, {"detect_ok": det_ok, "refuse_ok": ref_ok},
                  det_ok == n_det and ref_ok == n_ref and len(ctrl) == len(plan["controls"])),
        criterion("E12.C6", "a second uninterrupted reference on a different CPU set of the same width is "
                            "byte-identical", f"{len(plan['c6'])}/{len(plan['c6'])}", f"{c6_ok}/{len(c6)}",
                  c6_ok == len(plan["c6"]) and len(c6) == len(plan["c6"])),
    ]
    metrics = {"runs": n, "planned_kills": len(atts), "landed": len(landed), "landed_external": ext,
               "landed_internal": intl, "landed_by_internal_kind": by_kind,
               "missed_kills": sum(1 for a in atts if a["completed_anyway"]),
               "per_run": [{"unit": r["unit"]["name"], "cpus": r["unit"]["cpus"], "seed": r["unit"]["seed"],
                            "kills": [{"mode": a["kill"]["mode"], "stage": a["kill"].get("stage"),
                                       "spec": a.get("kill_env") or a.get("target_update"), "landed": a["landed"],
                                       "committed_before": a["committed_before"],
                                       "committed_after": a["committed_after"]} for a in r["interrupted"]["attempts"]],
                            "abandoned_rows": r["compare"]["abandoned_rows"],
                            "aside_files": len(r["compare"]["aside_files"]),
                            "all_files_identical": r["compare"]["c4_all_files"]} for r in runs]}
    return {"version": VERSION, "plan": {"scale": ctx.scale, **{k: v for k, v in plan.items()}},
            "config": {"family": FAMILY, "level": LEVEL, "arm": ARM, "types": TYPES, "dp_xla_flags": DP_XLA,
                       "omp_num_threads": 2, "lanes": lane_tasks},
            "seeds": {"learner_seeds": {un["name"]: un["seed"] for un in units}, "seed_base": plan["seed_base"],
                      "kill_plan_rule": "proc_e12v2.kill_plans (rng.hash4 on the learner seed)"},
            "metrics": metrics, "criteria": criteria,
            "failures": [{"task": f.get("task"), "name": f.get("name"), "error": f["error"][-2000:]}
                         for f in failures]}

#!/usr/bin/env python3
"""Independent recomputation of E12/v2 C1-C6 and per-attempt stage verification from the RAW files (review c6/r11).

Reviewer-written, standard library only; does NOT import crucible6 or proc_e12v2. Read-only on the raw directory.

    python3 -I recompute_e12v2.py RAW_DIR OUT_JSON [REGISTRATION_SRC_TREE REGISTRATION_SCRIPTS_TREE]

What it checks (see M3_E12v2_REVIEW.md for the interpretation):
  * compared-file sets and whole-file byte equality (chunked byte comparison, not hashes) for int vs ref, ref2 vs ref,
    detection controls vs ref; the exact expected file set; any extra top-level entry or sub-directory is reported
  * commit records of every ref/int/ref2/control directory re-verified (files exist, size + sha256, curve prefix sha256)
  * aside/: every abandoned curve tail is the reference curve's byte range starting at the row after the committed
    update named in train.log (stricter than proc_e12v2, which only matches rows by update number); every set-aside
    checkpoint file is either byte-equal to the reference's file or (a .tmp) a byte prefix of it
  * landed kills from recorded return codes + per-process timing.jsonl (complete event only in the last process)
  * per-attempt stage signatures (k-th occurrence semantics re-derived from m3_killhook / m3_resume source reading)
  * death-time reconstruction for internal kills, anchored on external kills (curve-row time + recorded delay)
  * resumes from u > 0
  * controls: corruption really applied (aside vs base), refusal logged, fallback point, equality; refusal dirs'
    whole trees byte-equal to the base's
  * CPU affinity of every process vs plan.json; identity.json fields; kill variable absent from compared files
"""
import hashlib
import json
import re
import sys
from pathlib import Path

RAW = Path(sys.argv[1])
OUT = Path(sys.argv[2])
REG_SRC = sys.argv[3] if len(sys.argv) > 3 else None
REG_SCRIPTS = sys.argv[4] if len(sys.argv) > 4 else None
UNCOMPARED = {"train.log", "timing.jsonl", "SHA256SUMS"}
DP_XLA = "--xla_force_host_platform_device_count=4 --xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2"
issues = []


def issue(msg):
    issues.append(msg)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def same_bytes(a: Path, b: Path) -> bool:
    if a.stat().st_size != b.stat().st_size:
        return False
    with open(a, "rb") as fa, open(b, "rb") as fb:
        while True:
            x, y = fa.read(1 << 22), fb.read(1 << 22)
            if x != y:
                return False
            if not x:
                return True


def cpuset(s):
    out = set()
    for part in s.split(","):
        a, _, b = part.partition("-")
        out |= set(range(int(a), int(b or a) + 1))
    return out


def jl(p: Path):
    out = []
    if p.exists():
        for ln in p.read_bytes().split(b"\n"):
            if ln.strip():
                out.append(json.loads(ln))
    return out


def compared_set(d: Path):
    files, others = [], []
    for p in sorted(d.iterdir()):
        if p.is_file():
            if p.name not in UNCOMPARED:
                files.append(p.name)
        elif p.name != "aside":
            others.append(p.name)
    return files, others


def expected_set(updates, ckpt):
    s = {"identity.json", "meta.json", "init.msgpack", "curve.jsonl", "checkpoints.jsonl", "complete.json",
         "final.msgpack"}
    for u in range(ckpt, updates + 1, ckpt):
        s |= {f"state_{u:05d}.msgpack", f"ckpt_{u:05d}.msgpack"}
    return s


def compare_dirs(ref: Path, run: Path, updates, ckpt):
    a, oa = compared_set(ref)
    b, ob = compared_set(run)
    diff = [n for n in sorted(set(a) & set(b)) if not same_bytes(ref / n, run / n)]
    exp = expected_set(updates, ckpt)
    return {"n_ref": len(a), "n_run": len(b), "only_ref": sorted(set(a) - set(b)), "only_run": sorted(set(b) - set(a)),
            "differ": diff, "sets_equal": a == b, "all_equal": a == b and not diff,
            "ref_is_expected_set": set(a) == exp, "run_is_expected_set": set(b) == exp,
            "non_file_entries": {"ref": oa, "run": ob},
            "final_equal": all(n in a and n in b and n not in diff for n in (f"state_{updates:05d}.msgpack",
                                                                             "final.msgpack")),
            "curve_equal": "curve.jsonl" in a and "curve.jsonl" in b and "curve.jsonl" not in diff}


def verify_records(d: Path, updates, ckpt, complete_expected=True):
    """Every commit record verifies; record u sequence; curve prefix sha; complete.json consistent."""
    res = {"ok": True, "n": 0, "us": []}
    curve = (d / "curve.jsonl").read_bytes() if (d / "curve.jsonl").exists() else b""
    lines = curve.split(b"\n")
    raw = (d / "checkpoints.jsonl").read_bytes() if (d / "checkpoints.jsonl").exists() else b""
    if raw and not raw.endswith(b"\n"):
        res["ok"] = False
        res["torn_tail"] = True
    for ln in raw.split(b"\n")[:-1]:
        r = json.loads(ln)
        res["us"].append(r["u"])
        for name, f in r["files"].items():
            p = d / name
            if not p.exists():
                res["ok"] = False
                res.setdefault("missing", []).append(name)
                continue
            b = p.read_bytes()
            if len(b) != f["bytes"] or sha(b) != f["sha256"]:
                res["ok"] = False
                res.setdefault("bad", []).append(name)
        rows = r["curve_rows"]
        pre = b"".join(x + b"\n" for x in lines[:rows])
        if rows != r["u"] or sha(pre) != r["curve_prefix_sha256"]:
            res["ok"] = False
            res.setdefault("bad_prefix", []).append(r["u"])
        want = {f"state_{r['u']:05d}.msgpack", f"ckpt_{r['u']:05d}.msgpack"} | (
            {"final.msgpack"} if r["u"] == updates else set())
        if set(r["files"]) != want:
            res["ok"] = False
            res.setdefault("unexpected_files", []).append(r["u"])
    res["n"] = len(res["us"])
    if complete_expected:
        if res["us"] != list(range(ckpt, updates + 1, ckpt)):
            res["ok"] = False
            res["bad_sequence"] = True
        cj = json.loads((d / "complete.json").read_bytes())
        if cj.get("updates_run") != updates or cj.get("final_sha256") != sha((d / "final.msgpack").read_bytes()) \
                or cj.get("identity_sha256") != sha((d / "identity.json").read_bytes()):
            res["ok"] = False
            res["bad_complete"] = True
        if lines[-1] != b"" or len(lines) - 1 != updates:
            res["ok"] = False
            res["bad_curve_rows"] = len(lines) - 1
        ups = [json.loads(x)["update"] for x in lines[:-1]]
        if ups != list(range(1, updates + 1)):
            res["ok"] = False
            res["bad_curve_updates"] = True
    return res


def processes(d: Path):
    """Per-process view of timing.jsonl, in order of process_start, with train.log lines assigned by time."""
    ev = jl(d / "timing.jsonl")
    procs, by = [], {}
    for e in ev:
        if e["event"] == "process_start":
            p = {"pid": e["pid"], "t_start": e["time"], "affinity": e["affinity"], "hook": e["kill_hook_active"],
                 "events": [], "log": []}
            procs.append(p)
            by[e["pid"]] = p
        else:
            by[e["pid"]]["events"].append(e)
    # train.log lines carry HH:MM:SS (UTC); assign each line to the last process started at or before it
    if (d / "train.log").exists():
        for ln in (d / "train.log").read_text().splitlines():
            hh, mm, ss = (int(x) for x in ln[:8].split(":"))
            sod = hh * 3600 + mm * 60 + ss
            owner = None
            for p in procs:
                if int(p["t_start"]) % 86400 <= sod:
                    owner = p
            (owner or procs[0])["log"].append(ln[9:])
    for p in procs:
        st = [e for e in p["events"] if e["event"] in ("started", "resumed")]
        p["start_event"] = st[0] if st else None
        p["chunks"] = [e for e in p["events"] if e["event"] == "chunk"]
        p["complete"] = any(e["event"] == "complete" for e in p["events"])
        m = [re.search(r"RESUME from the committed checkpoint u=(\d+)", x) for x in p["log"]]
        m = [int(x.group(1)) for x in m if x]
        p["resume_u_log"] = m[0] if m else (0 if any("no committed checkpoint" in x for x in p["log"]) else None)
        p["aside_lines"] = [x for x in p["log"] if x.startswith("set aside")]
    return procs


def aside_check(ref: Path, run: Path, procs):
    """Every aside file vs the reference: curve tails are the exact reference byte range after the committed u;
    checkpoint files equal the reference's file; .tmp files are byte prefixes of it; checkpoint-record tails are a
    prefix of the reference's remaining records."""
    out = {"files": [], "complete_rows": 0, "fragments": 0, "ok": True}
    aside = run / "aside"
    if not aside.is_dir():
        return out
    ref_curve = (ref / "curve.jsonl").read_bytes()
    offs = [0]
    for ln in ref_curve.split(b"\n")[:-1]:
        offs.append(offs[-1] + len(ln) + 1)            # offs[u] = byte offset of the row for update u+1
    ref_ck = (ref / "checkpoints.jsonl").read_bytes()
    logs = [x for p in procs for x in p["aside_lines"]]
    for p in sorted(aside.iterdir()):
        b = p.read_bytes()
        name = p.name[5:]
        rec = {"file": p.name, "bytes": len(b)}
        if name == "curve.jsonl":
            m = [re.search(r"aside/" + re.escape(p.name) + r" \(abandoned tail after u=(\d+)\)", x) for x in logs]
            m = [int(x.group(1)) for x in m if x]
            u = m[0] if m else None
            rec["after_u"] = u
            ok = u is not None and ref_curve[offs[u]:offs[u] + len(b)] == b and offs[u] + len(b) <= len(ref_curve)
            rec["exact_ref_range"] = ok
            rec["complete_rows"] = b.count(b"\n")
            rec["fragment_bytes"] = len(b) - (b.rfind(b"\n") + 1)
            out["complete_rows"] += rec["complete_rows"]
            out["fragments"] += 1 if rec["fragment_bytes"] else 0
        elif name == "checkpoints.jsonl":
            ok = b in ref_ck and len(b) > 0
            rec["substring_of_ref_records"] = ok
        elif name.endswith(".tmp"):
            full = ref / name[:-4]
            fb = full.read_bytes()
            ok = fb.startswith(b) and len(b) < len(fb)
            rec.update(prefix_of_ref=ok, frac_of_ref=round(len(b) / len(fb), 4))
        else:
            ok = (ref / name).exists() and same_bytes(ref / name, p)
            rec["equal_to_ref"] = ok
        rec["ok"] = ok
        out["ok"] &= ok
        out["files"].append(rec)
    return out


def main():
    plan = json.loads((RAW / "plan.json").read_text())
    units = {u["name"]: u for u in plan["units"]}
    runs = {r["unit"]["name"]: r for r in jl(RAW / "runs.jsonl")}
    c6rec = {r["unit"]: r for r in jl(RAW / "c6.jsonl")}
    ctrl = {r["unit"]: r for r in jl(RAW / "controls.jsonl")}
    failures = jl(RAW / "failures.jsonl")
    result = {"units": {}, "issues": issues}
    tot = {"landed": 0, "external": 0, "internal": 0, "by_kind": {}, "planned": 0}
    resumes_gt0, resumes_gt0_trained, resumes_total = 0, 0, 0
    for name, un in units.items():
        base = RAW / "units" / name
        ref, run = base / "ref", base / "int"
        U, CK, CH = un["updates"], un["ckpt_every"], un["chunk"]
        rr = runs[name]
        R = {"cpus": un["cpus"], "seed": un["seed"]}
        # identity.json
        ident = json.loads((ref / "identity.json").read_text())
        env = ident["runtime"]["env"]
        want_xla = None if un["devices"] == 1 else DP_XLA
        R["identity_ok"] = (ident["seed"] == un["seed"] and ident["devices"] == un["devices"] and
                            ident["planned_updates"] == U and ident["chunk"] == CH and ident["ckpt_every"] == CK and
                            ident["count_bonus"] == un["count_bonus"] and env["XLA_FLAGS"] == want_xla and
                            env["OMP_NUM_THREADS"] == "2" and env["JAX_PLATFORMS"] == "cpu" and
                            env["CUDA_VISIBLE_DEVICES"] == "" and ident["code"]["dirty"] is False and
                            (REG_SRC is None or ident["code"]["src"] == REG_SRC) and
                            (REG_SCRIPTS is None or ident["code"]["scripts"] == REG_SCRIPTS))
        if not R["identity_ok"]:
            issue(f"{name}: identity fields unexpected")
        # comparisons
        R["cmp"] = compare_dirs(ref, run, U, CK)
        R["records_ref"] = verify_records(ref, U, CK)
        R["records_int"] = verify_records(run, U, CK)
        for d in (ref, run):
            for n in compared_set(d)[0]:
                if b"E12V2_KILL" in (d / n).read_bytes():
                    issue(f"{name}: kill variable name inside {d.name}/{n}")
        # processes
        pref = processes(ref)
        R["ref_processes"] = len(pref)
        R["ref_ok"] = (len(pref) == 1 and pref[0]["complete"] and not pref[0]["hook"] and
                       set(pref[0]["affinity"]) == cpuset(un["cpus"]) and rr["reference"]["returncode"] == 0)
        P = processes(run)
        atts = rr["interrupted"]["attempts"]
        fins = rr["interrupted"]["final_attempts"]
        R["n_processes"] = len(P)
        R["n_attempts"] = len(atts) + len(fins)
        if len(P) != len(atts) + len(fins):
            issue(f"{name}: {len(P)} processes vs {len(atts)}+{len(fins)} attempts")
        for p in P:
            if set(p["affinity"]) != cpuset(un["cpus"]):
                issue(f"{name}: process {p['pid']} affinity {p['affinity']} != {un['cpus']}")
        if [p["complete"] for p in P] != [False] * (len(P) - 1) + [True]:
            issue(f"{name}: complete event not exactly in the last process")
        R["aside"] = aside_check(ref, run, P)
        # landed kills and stage signatures
        ref_curve = (ref / "curve.jsonl").read_bytes()
        offs = [0]
        for ln in ref_curve.split(b"\n")[:-1]:
            offs.append(offs[-1] + len(ln) + 1)
        # death-time reconstruction: anchor on external attempts
        L, D = [None] * len(atts), [None] * len(atts)
        for j, a in enumerate(atts):
            if a["kill"]["mode"] == "external":
                p = P[j]
                hit = [e for e in p["chunks"] if e["u"] >= a["target_update"]]
                if hit:
                    D[j] = hit[0]["time"] + a["kill"]["delay_s"]
                    L[j] = D[j] - a["wall_s"]
        for _ in range(len(atts)):
            for j in range(len(atts)):
                if L[j] is None and D[j] is not None:
                    L[j] = D[j] - atts[j]["wall_s"]
                if D[j] is None and L[j] is not None:
                    D[j] = L[j] + atts[j]["wall_s"]
                if j + 1 < len(atts) and D[j] is None and L[j + 1] is not None:
                    D[j] = L[j + 1]
                if j > 0 and L[j] is None and D[j - 1] is not None:
                    L[j] = D[j - 1]
        R["attempts"] = []
        for j, a in enumerate(atts):
            p, nxt = P[j], P[j + 1]
            k = a["kill"]
            landed = a["returncode"] == -9 and not p["complete"]
            A = {"mode": k["mode"], "stage": k.get("stage"), "spec": a.get("kill_env") or a.get("target_update"),
                 "rc": a["returncode"], "landed": landed, "hook_flag_ok": p["hook"] == (k["mode"] == "internal"),
                 "u0": (p["start_event"]["u"] if p["start_event"] else p["resume_u_log"]),
                 "start_event": bool(p["start_event"]), "chunks_in_process": [e["u"] for e in p["chunks"]],
                 "committed_before": a["committed_before"], "committed_after": a["committed_after"],
                 "rows_after": a["curve_rows_after"], "next_resume_u": nxt["resume_u_log"],
                 "next_aside": nxt["aside_lines"]}
            if not A["hook_flag_ok"]:
                issue(f"{name} attempt {j}: kill_hook_active flag does not match the mode")
            if D[j] is not None:
                A["startup_s"] = round(p["t_start"] - L[j], 2)
                A["death_t"] = round(D[j], 2)
            tot["planned"] += 1
            if landed:
                tot["landed"] += 1
                tot[k["mode"]] += 1
                if k["mode"] == "internal":
                    tot["by_kind"][k["stage"]] = tot["by_kind"].get(k["stage"], 0) + 1
            u0 = A["u0"]
            sig, why = None, ""
            if k["mode"] == "internal":
                st, kk, frac = a["kill_env"].split(":")
                kk, frac = int(kk), float(frac)
                nch = len(p["chunks"])
                ck_us = [e["u"] for e in p["chunks"] if e["u"] % CK == 0 or e["u"] == U]
                if st == "mid_update":
                    durs = [e["seconds"] for e in p["chunks"]]
                    exp_delay = frac * (min(durs[:kk - 1]) if kk > 1 else 5.0)
                    t_chunk_start = p["chunks"][kk - 2]["time"] if kk > 1 else p["start_event"]["time"]
                    A["chunk_k_start_t"] = round(t_chunk_start, 2)
                    A["timer_delay_s"] = round(exp_delay, 3)
                    A["fastest_chunk_s"] = min(durs) if durs else None
                    A["typical_chunk_s"] = sorted(durs)[len(durs) // 2] if durs else None
                    if D[j] is not None:
                        A["death_after_chunk_k_start_s"] = round(D[j] - t_chunk_start, 2)
                    rows_k = u0 + (kk - 1) * CH
                    sig = nch == kk - 1 and a["curve_rows_after"] == rows_k
                    why = f"{nch} chunks logged (k-1={kk - 1}); rows after {a['curve_rows_after']} (= u0+(k-1)*chunk {rows_k})"
                elif st in ("curve_partial", "curve_synced"):
                    end_u = u0 + kk * CH
                    tail = [x for x in R["aside"]["files"] if x.get("after_u") == a["committed_after"]
                            and x["file"].endswith("curve.jsonl")]
                    # the tail the NEXT process set aside: bytes from the committed u to the kill point
                    nb = [int(re.search(r"set aside (\d+) bytes of curve", x).group(1)) for x in nxt["aside_lines"]
                          if "bytes of curve" in x]
                    full = offs[end_u] - offs[a["committed_after"]]
                    chunk_bytes = offs[end_u] - offs[end_u - CH]
                    if st == "curve_partial":
                        want = offs[end_u - CH] - offs[a["committed_after"]] + int(frac * chunk_bytes)
                    else:
                        want = full
                    sig = nch == kk - 1 and nb == [want]
                    why = f"{nch} chunks logged (k-1={kk - 1}); next process set aside {nb} bytes, expected {want}"
                elif st == "ckpt_partial":
                    seq = []
                    for cu in range(u0 + CK - (u0 % CK), U + 1, CK):
                        seq += [f"state_{cu:05d}.msgpack", f"ckpt_{cu:05d}.msgpack"] + (
                            ["final.msgpack"] if cu == U else [])
                    tgt = seq[kk - 1]
                    tmp = [x for x in nxt["aside_lines"] if f"set aside {tgt}.tmp " in x]
                    rec = [x for x in R["aside"]["files"] if x["file"].endswith(tgt + ".tmp")]
                    fr = rec[0]["frac_of_ref"] if rec else None
                    sig = bool(tmp) and rec and rec[0]["ok"] and abs(fr - frac) < 1e-3
                    why = f"k-th checkpoint file {tgt}: .tmp set aside {bool(tmp)}, prefix of ref {rec[0]['ok'] if rec else None}, fraction {fr} (planned {frac})"
                elif st in ("ckpt_renamed", "ckpt_committed"):
                    cus = [cu for cu in range(u0 + 1, U + 1) if cu % CK == 0 or cu == U]
                    cu = cus[kk - 1]
                    renamed = [x for x in nxt["aside_lines"] if f"set aside state_{cu:05d}.msgpack " in x or
                               f"set aside ckpt_{cu:05d}.msgpack " in x]
                    if st == "ckpt_renamed":
                        sig = a["committed_after"] < cu and len(renamed) == 2 and cu in [e["u"] for e in p["chunks"]]
                    else:
                        sig = a["committed_after"] == cu and not renamed and nxt["resume_u_log"] == cu
                    why = f"k-th checkpoint u={cu}; committed after {a['committed_after']}; renamed files set aside {len(renamed)}; next resume u={nxt['resume_u_log']}"
                elif st == "resume_loaded":
                    sig = (p["start_event"] is None and not p["chunks"] and p["resume_u_log"] is not None)
                    why = f"no started/resumed event, no chunk, log resume point u={p['resume_u_log']}"
                A["stage_signature_ok"] = bool(sig)
                A["stage_evidence"] = why
                if not sig:
                    issue(f"{name} attempt {j} ({a['kill_env']}): stage signature NOT confirmed: {why}")
            else:
                A["target_update"] = a["target_update"]
                A["rows_at_kill"] = a.get("curve_rows_at_kill")
                A["after_resume_point"] = p["start_event"] is not None
                A["delay_s"] = k["delay_s"]
                # where did it land? the next process's set-aside record tells
                if any(".tmp" in x for x in nxt["aside_lines"]):
                    where = "inside a checkpoint file write (.tmp set aside)"
                elif any(re.search(r"set aside (state|ckpt)_", x) for x in nxt["aside_lines"]):
                    where = "after checkpoint rename, before its commit record"
                elif a["committed_after"] < a["curve_rows_after"] and a["curve_rows_after"] % CK == 0:
                    where = "after a checkpoint update's curve rows, before any checkpoint file (carry serialization)"
                elif a["curve_rows_after"] % CH:
                    where = "inside a curve append"
                else:
                    where = "during a chunk computation (or between chunk and its log)"
                A["landed_where"] = where
                if not A["after_resume_point"]:
                    issue(f"{name} attempt {j}: external kill before the resume point")
            R["attempts"].append(A)
        # resumes
        for p in P:
            u = p["resume_u_log"]
            if u is not None:
                resumes_total += 1
                if u > 0:
                    resumes_gt0 += 1
                    if p["chunks"]:
                        resumes_gt0_trained += 1
                        if p["chunks"][0]["u"] != u + CH:
                            issue(f"{name}: process {p['pid']} resumed at {u} but first chunk ended at {p['chunks'][0]['u']}")
        R["every_run_landed"] = any(x["landed"] for x in R["attempts"])
        R["complete"] = (run / "complete.json").exists() and rr["interrupted"]["complete"]
        R["c2"] = R["cmp"]["final_equal"]
        R["c3"] = R["cmp"]["curve_equal"] and all(x["ok"] for x in R["aside"]["files"]
                                                   if x["file"].endswith("-curve.jsonl"))
        R["c4"] = R["cmp"]["all_equal"] and R["cmp"]["run_is_expected_set"] and R["records_int"]["ok"] and \
            R["records_ref"]["ok"]
        result["units"][name] = R
    # C6
    c6 = {}
    for name, un in units.items():
        r2 = RAW / "units" / name / "ref2"
        if not r2.exists():
            continue
        pr = processes(r2)
        c = compare_dirs(RAW / "units" / name / "ref", r2, un["updates"], un["ckpt_every"])
        c6[name] = {"rc": c6rec[name]["run"]["returncode"], "cpus": un.get("c6_cpus"),
                    "affinity_ok": len(pr) == 1 and set(pr[0]["affinity"]) == cpuset(un["c6_cpus"]) and
                    un["c6_cpus"] != un["cpus"], "all_equal": c["all_equal"], "n_files": c["n_ref"],
                    "records_ok": verify_records(r2, un["updates"], un["ckpt_every"])["ok"]}
    result["c6"] = c6
    # controls
    C = {}
    for name, cr in ctrl.items():
        un = units[name]
        cb = RAW / "units" / name / "controls"
        basep = cb / "base"
        last = 2 * un["ckpt_every"]
        bt = {str(p.relative_to(basep)): p.read_bytes() for p in sorted(basep.rglob("*")) if p.is_file()}
        brec = [json.loads(x) for x in (basep / "checkpoints.jsonl").read_bytes().split(b"\n")[:-1]]
        bp = processes(basep)
        E = {"base_records": [r["u"] for r in brec], "base_rc": cr["base"]["returncode"],
             "base_hook": [p["hook"] for p in bp], "base_affinity_ok": all(set(p["affinity"]) == cpuset(un["cpus"])
                                                                           for p in bp), "detect": {}, "refuse": {}}
        for kind in ("truncate", "flip", "torn"):
            d = cb / kind
            ps = processes(d)
            tl = (d / "train.log").read_text()
            aside = {p.name[5:]: p.read_bytes() for p in sorted((d / "aside").iterdir())}
            st = f"state_{last:05d}.msgpack"
            if kind == "truncate":
                a_ = aside.get(st, b"")
                applied = bt[st].startswith(a_) and 0.05 <= len(a_) / len(bt[st]) < 0.95
                info = f"set-aside {st} is a {len(a_) / len(bt[st]):.3f} byte prefix of the base's"
            elif kind == "flip":
                a_ = aside.get(st, b"")
                nd = [i for i in range(len(a_)) if a_[i] != bt[st][i]] if len(a_) == len(bt[st]) else None
                applied = nd is not None and len(nd) == 1 and bin(a_[nd[0]] ^ bt[st][nd[0]]).count("1") == 1
                info = f"same size; differing bytes {nd[:3] if nd else nd}"
            else:
                a_ = aside.get("checkpoints.jsonl", b"")
                lastline = (bt["checkpoints.jsonl"].split(b"\n")[-2])
                applied = 0 < len(a_) < len(lastline) and lastline.startswith(a_)
                info = f"set-aside record tail {len(a_)} of {len(lastline)} bytes, prefix {lastline.startswith(a_)}"
            m = re.findall(r"RESUME from the committed checkpoint u=(\d+)", tl)
            cmpd = compare_dirs(RAW / "units" / name / "ref", d, un["updates"], un["ckpt_every"])
            logged = ("REFUSED" in tl and f"{st} fails verification" in tl) if kind != "torn" else \
                "records not kept (torn or refused)" in tl
            E["detect"][kind] = {"corruption_applied": applied, "corruption": info, "rc": cr["detect"][kind]["returncode"],
                                 "complete": (d / "complete.json").exists(), "refusal_logged": logged,
                                 "resumed_from": int(m[0]) if m else None, "expected": last - un["ckpt_every"],
                                 "all_equal": cmpd["all_equal"], "records_ok": verify_records(d, un["updates"],
                                                                                              un["ckpt_every"])["ok"],
                                 "affinity_ok": all(set(p["affinity"]) == cpuset(un["cpus"]) for p in ps),
                                 "processes": len(ps)}
        for kind in ("seed", "count_bonus", "devices", "pool", "xla_flags"):
            d = cb / f"refuse-{kind}"
            t = {str(p.relative_to(d)): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}
            out = (cb / "logs" / f"refuse-{kind}.stdout").read_text(errors="replace")
            field = {"seed": "seed:", "count_bonus": "count_bonus:", "devices": "devices:", "pool": "train_pool.",
                     "xla_flags": "runtime.env.XLA_FLAGS:"}[kind]
            E["refuse"][kind] = {"rc": cr["refuse"][kind]["returncode"], "tree_equals_base": t == bt,
                                 "refused_logged": "REFUSED: identity differs" in out, "field_named": field in out}
        C[name] = E
    result["controls"] = C
    # criteria
    us = result["units"]
    kinds = ("mid_update", "curve_partial", "curve_synced", "ckpt_partial", "ckpt_renamed", "ckpt_committed",
             "resume_loaded")
    by_kind = {k: tot["by_kind"].get(k, 0) for k in kinds}
    c1 = {"runs": len(us), "planned": tot["planned"], "landed": tot["landed"], "external": tot["external"],
          "internal": tot["internal"], "by_kind": by_kind, "every_run_landed": all(u["every_run_landed"] for u in us.values()),
          "complete": sum(u["complete"] for u in us.values()), "failed_tasks": len(failures)}
    c1["pass"] = (c1["runs"] == 12 and c1["every_run_landed"] and c1["landed"] >= 24 and c1["external"] >= 8 and
                  c1["internal"] >= 12 and min(by_kind.values()) >= 2 and c1["complete"] == 12 and not failures)
    det = [v for e in C.values() for v in e["detect"].values()]
    ref_ = [v for e in C.values() for v in e["refuse"].values()]
    det_ok = sum(1 for v in det if v["corruption_applied"] and v["rc"] == 0 and v["complete"] and v["refusal_logged"]
                 and v["resumed_from"] == v["expected"] and v["all_equal"])
    ref_ok = sum(1 for v in ref_ if v["rc"] == 3 and v["tree_equals_base"] and v["refused_logged"] and v["field_named"])
    result["criteria"] = {
        "C1": c1,
        "C2": f"{sum(u['c2'] for u in us.values())}/{len(us)}",
        "C3": f"{sum(u['c3'] for u in us.values())}/{len(us)} (abandoned complete rows "
              f"{sum(u['aside']['complete_rows'] for u in us.values())}, fragments "
              f"{sum(u['aside']['fragments'] for u in us.values())}, runs with aside curve rows "
              f"{sum(1 for u in us.values() if u['aside']['complete_rows'] or u['aside']['fragments'])})",
        "C4": f"{sum(u['c4'] for u in us.values())}/{len(us)}",
        "C5": {"detect": f"{det_ok}/{len(det)}", "refuse": f"{ref_ok}/{len(ref_)}"},
        "C6": f"{sum(1 for v in c6.values() if v['rc'] == 0 and v['all_equal'] and v['affinity_ok'])}/{len(c6)}",
    }
    result["resumes"] = {"processes_with_a_resume_point": resumes_total, "from_u_gt_0": resumes_gt0,
                         "from_u_gt_0_and_trained": resumes_gt0_trained}
    OUT.write_text(json.dumps(result, indent=1, default=str) + "\n")
    print(json.dumps({"criteria": result["criteria"], "resumes": result["resumes"], "issues": issues}, indent=1))


if __name__ == "__main__":
    main()

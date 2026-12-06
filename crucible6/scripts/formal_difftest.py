"""Differential testing of crucible6.formal.kernel against mmverify.py and metamath-knife (WS-H; contract v4 5.6
T2/T6). Development tool: its runs are NOT E8 evidence (E8 is registered by the lead before its evidence run).

    CUDA_VISIBLE_DEVICES="" PYTHONPATH=src taskset -c 88-95 python scripts/formal_difftest.py \
        --seed-base 9920000 --n-found 120 --procs 8

Per generated foundation (gen.foundation(seed_base + i)): mmdiff.cases_for() = reference proofs, registry-citing
reference proofs, every mutation operator on each, random label sequences; plus (with --f0) the F0 corpus with
its mutants. Each case is verified by the kernel (default Budget; UNKNOWN cases are excluded from the comparison
and counted) and, as a full .mm file, by both external tools. Raw output: <out>/<stamp>-<commit>/cases.jsonl,
foundations/, disagreements/ (the .mm files of any disagreeing case), summary.json, SHA256SUMS.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time

from crucible6.formal import f0, gen, kernel, mmdiff
from crucible6.formal.mutate import ALLOWED, circular, mutants
from crucible6.formal.registry import RegistryView


def _case_rows(tag, fd, cases, outdir):
    rows = []
    for ci, (kind, op, entries, thm) in enumerate(cases):
        v = kernel.verify(fd, RegistryView(fd.hash, tuple(entries)), thm)
        mm = mmdiff.to_mm(fd, entries, thm)
        row = {"src": tag, "case": ci, "kind": kind, "op": op, "foundation": fd.hash,
               "n_registry": len(entries), "kernel": v.status, "reason": v.reason, "detail": v.detail,
               "steps": v.steps, "mm_sha256": hashlib.sha256(mm.encode()).hexdigest()}
        if v.status != "UNKNOWN":
            res = mmdiff.run_tools(mm)
            row["mmverify"] = res["mmverify"][0]
            row["knife"] = res["knife"][0]
            row["agree"] = res["mmverify"][0] == res["knife"][0] == v.accepted
            if not row["agree"]:
                os.makedirs(os.path.join(outdir, "disagreements"), exist_ok=True)
                with open(os.path.join(outdir, "disagreements", f"{tag}-{ci}.mm"), "w") as fh:
                    fh.write(mm)
                row["tool_tail"] = {k: r[1][-200:] for k, r in res.items()}
        if kind == "mutant" and ALLOWED.get(op) is not None:
            row["reason_ok"] = v.status == "REJECT" and v.reason in ALLOWED[op]
        if kind == "circular":
            row["reason_ok"] = v.status == "REJECT" and v.reason == "forward_or_self_reference"
        rows.append(row)
    return rows


def work_foundation(args):
    seed, outdir, n_ref, n_cite, n_random = args
    t0 = time.time()
    G = gen.foundation(seed)
    fd = G.foundation
    with open(os.path.join(outdir, "foundations", f"{seed}.mm"), "wb") as fh:
        fh.write(fd.text)
    cases = mmdiff.cases_for(fd, seed, n_ref=n_ref, n_cite=n_cite, n_random=n_random)
    rows = _case_rows(str(seed), fd, cases, outdir)
    meta = {"seed": seed, "seed_used": G.seed_used, "hash": fd.hash, "meta": G.meta, "n_cases": len(rows),
            "seconds": round(time.time() - t0, 2)}
    return meta, rows


def work_f0(outdir):
    fd = f0.load_f0()
    items, reg = f0.corpus()
    cases = []
    for i, (_n, t, _v) in enumerate(items):
        e = reg.prefix(i).entries
        cases.append(("valid" if not e else "valid_cite", "", e, t))
        cases += [("mutant", op, e, m) for op, _k, m in mutants(fd, e, t, 20261206, i, per_op=2)]
        cases += [("circular", name, e, m) for name, m in circular(e, t)]
    from crucible6.formal.rand import Draws, PH_CASES
    d = Draws(20261206, PH_CASES)
    for _r in range(40):
        i = d.below(len(items))
        cases.append(("random", "", reg.prefix(i).entries, mmdiff.random_proof(fd, reg.prefix(i).entries,
                                                                                items[i][1], d)))
    return {"seed": "F0", "hash": fd.hash, "n_cases": len(cases)}, _case_rows("F0", fd, cases, outdir)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-base", type=int, default=9_920_000)
    ap.add_argument("--n-found", type=int, default=120)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--n-ref", type=int, default=8)
    ap.add_argument("--n-cite", type=int, default=4)
    ap.add_argument("--n-random", type=int, default=8)
    ap.add_argument("--f0", action="store_true", default=True)
    ap.add_argument("--out", default="/workspace/crucible6-work/formal-difftest")
    a = ap.parse_args(argv)
    here = os.path.dirname(os.path.abspath(__file__))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=os.path.dirname(here),
                                capture_output=True, text=True).stdout.strip())
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    outdir = os.path.join(a.out, f"{stamp}-{commit[:9]}")
    os.makedirs(os.path.join(outdir, "foundations"), exist_ok=True)
    t0 = time.time()
    tasks = [(a.seed_base + i, outdir, a.n_ref, a.n_cite, a.n_random) for i in range(a.n_found)]
    metas, rows = [], []
    with mp.Pool(a.procs) as pool:
        f0res = pool.apply_async(work_f0, (outdir,)) if a.f0 else None
        for meta, r in pool.imap(work_foundation, tasks):
            metas.append(meta)
            rows += r
            print(f"{meta['seed']} cases={meta['n_cases']} {meta['seconds']}s total={len(rows)}", flush=True)
        if f0res is not None:
            meta, r = f0res.get()
            metas.append(meta)
            rows += r
    with open(os.path.join(outdir, "cases.jsonl"), "w") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    compared = [r for r in rows if "agree" in r]
    by = collections.Counter((r["kind"], r["op"], r["kernel"], r.get("mmverify"), r.get("knife")) for r in rows)
    reasons = collections.Counter((r["kind"], r["op"], r["kernel"], r["reason"]) for r in rows)
    swap = [r for r in compared if r["op"] == "swap"]
    summary = {
        "commit": commit, "src_dirty": dirty, "stamp": stamp, "seed_base": a.seed_base, "n_found": a.n_found,
        "tools": json.load(open(os.path.join(os.path.dirname(here), "docs", "env", "formal-tools.json")))
        if os.path.exists(os.path.join(os.path.dirname(here), "docs", "env", "formal-tools.json")) else {},
        "n_cases": len(rows), "n_compared": len(compared), "n_unknown": sum(r["kernel"] == "UNKNOWN" for r in rows),
        "n_kernel_accept": sum(r["kernel"] == "ACCEPT" for r in compared),
        "n_kernel_reject": sum(r["kernel"] == "REJECT" for r in compared),
        "n_agree_all_three": sum(r["agree"] for r in compared),
        "n_disagree": sum(not r["agree"] for r in compared),
        "mmverify_vs_kernel_disagree": sum(r["mmverify"] != (r["kernel"] == "ACCEPT") for r in compared),
        "knife_vs_kernel_disagree": sum(r["knife"] != (r["kernel"] == "ACCEPT") for r in compared),
        "t2_mutants_with_fixed_reason_class": sum("reason_ok" in r for r in rows if r["kind"] == "mutant"),
        "t2_reason_class_violations": sum(r.get("reason_ok") is False for r in rows if r["kind"] == "mutant"),
        "t3_circular_cases": sum(r["kind"] == "circular" for r in rows),
        "t3_violations": sum(r.get("reason_ok") is False for r in rows if r["kind"] == "circular"),
        "swap_mutants": len(swap), "swap_tools_unanimous_accept": sum(r["mmverify"] and r["knife"] for r in swap),
        "by_kind_op_verdicts": {" | ".join(map(str, k)): n for k, n in sorted(by.items(), key=str)},
        "by_kind_op_reason": {" | ".join(map(str, k)): n for k, n in sorted(reasons.items(), key=str)},
        "foundations": metas, "wall_seconds": round(time.time() - t0, 1), "python": sys.version.split()[0],
        "affinity": sorted(os.sched_getaffinity(0)),
    }
    with open(os.path.join(outdir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, sort_keys=True)
    sums = []
    for root, _d, files in os.walk(outdir):
        for f in sorted(files):
            p = os.path.join(root, f)
            sums.append(f"{hashlib.sha256(open(p, 'rb').read()).hexdigest()}  {os.path.relpath(p, outdir)}")
    with open(os.path.join(outdir, "SHA256SUMS"), "w") as fh:
        fh.write("\n".join(sorted(sums, key=lambda s: s.split("  ")[1])) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, (dict, list))}, indent=1))
    print("out:", outdir)


if __name__ == "__main__":
    main()

"""R2 review of the E8/v2 evidence run: independent recomputation of T1(a,b,d), T2, T3(a), T6 and T9 from the raw
.mm case files (not from the runner's in-memory pipeline).

For every .mm file under <raw>/mm/{T1,T6,T9}/<seed>/:
  * split it into the foundation (the raw foundations/ file, byte prefix) and the c6 blocks (registry entries
    thm.0..thm.n-1 and the submission thm.n), rebuild Theorem objects (thm.k.h.i -> h.i), replay the entries
    through the kernel to get their deps, and kernel-verify the submission;
  * run mmverify.py and metamath-knife on the file itself (formal.mmdiff.run_tools);
  * join with the runner's row (cases.jsonl) by (group, seed, file order) and compare: kernel status, tool verdicts;
  * T1 statements (t1-*.mm): independent semantic oracle (R2's FG evaluator in the drawn model M; R2's 729 F0
    models), local-rule validity.
Then the criteria are recomputed from these per-file results with this script's own aggregation.
PYTHONPATH must point at the run's commit (crucible6/src at 78d24fbd2).
"""
from __future__ import annotations

import argparse
import collections
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "m4_formal_evidence"))

from crucible6.formal import f0, gen, kernel, mmdiff  # noqa: E402
from crucible6.formal.kernel import Foundation, Theorem  # noqa: E402
from crucible6.formal.registry import RegistryView  # noqa: E402

# the registered fixed-class reason table (mutate.ALLOWED, restated here from the E8/v1 text)
DYN = {"stack_underflow", "typecode", "unification", "dv_violation", "final_stack"}
ALLOWED = {"delete": DYN, "duplicate": DYN, "wrong_f": {"unification", "dv_violation", "final_stack"},
           "wrong_f_typecode": {"typecode"}, "change_stmt": {"final_stack"}, "stmt_typecode": {"typecode"},
           "dv_drop": {"dv_violation"}}


def parse_blocks(rest: str):
    """[(label, stmt, ehyps, dv, proof)] of the c6 blocks appended by mmdiff.to_mm."""
    out, cur = [], None
    for ln in rest.split("\n"):
        if not ln:
            continue
        if ln == "${":
            cur = {"dv": [], "ehyps": []}
        elif ln == "$}":
            out.append(cur)
            cur = None
        elif ln.startswith("$d "):
            t = ln.split(" ")
            cur["dv"].append((t[1], t[2]))
        else:
            t = ln.split(" ")
            if t[1] == "$e":
                cur["ehyps"].append(tuple(t[2:-1]))
            elif t[1] == "$p":
                k = t.index("$=")
                lab = t[0]
                proof = tuple(("h." + x.rsplit(".h.", 1)[1]) if x.startswith(lab + ".h.") else x for x in t[k + 1:-1])
                cur.update(label=lab, stmt=tuple(t[2:k]), proof=proof)
            else:
                raise ValueError(f"unexpected line {ln[:60]}")
    return out


_FD_CACHE = {}


def foundation(raw: Path, group: str, seed: str):
    key = (group, seed)
    if key not in _FD_CACHE:
        if seed == "F0":
            p = raw / "foundations" / "F0.mm"
        elif group == "T9":
            p = raw / "foundations" / f"adv-{seed}.mm"
        else:
            p = raw / "foundations" / f"{seed}.mm"
        _FD_CACHE[key] = Foundation(p.read_bytes())
    return _FD_CACHE[key]


def kernel_verdict(fd, blocks):
    entries = []
    for i, b in enumerate(blocks[:-1]):
        t = Theorem(fd.hash, b["stmt"], tuple(b["ehyps"]), tuple(b["dv"]), b["proof"])
        v = kernel.verify(fd, RegistryView(fd.hash, tuple(entries)), t)
        if not v.accepted:
            return None, f"entry {i} not accepted: {v.reason}"
        entries.append(SimpleNamespace(index=i, stmt=t.stmt, ehyps=t.ehyps, dv=t.dv, deps=v.deps, proof=t.proof))
    b = blocks[-1]
    t = Theorem(fd.hash, b["stmt"], tuple(b["ehyps"]), tuple(b["dv"]), b["proof"])
    return t, kernel.verify(fd, RegistryView(fd.hash, tuple(entries)), t)


_SEM = {}
t_fd_text = [None]


def semantic(seed, t, seed_used=None):
    """Independent oracle: local-rule validity (hyps => stmt). FG: the drawn model of gen.foundation_text(seed_used)
    (no admission search), whose text must equal the raw foundation file."""
    if seed == "F0":
        import f0_semantics as S
        if "f0" not in _SEM:
            _SEM["f0"] = S.models()
        for s in (t.stmt,) + t.ehyps:
            if len(S.parse_all(s)) != 1:
                return False
        return S.locally_valid(list(t.ehyps), t.stmt, _SEM["f0"])[0]
    import fg_audit
    if seed not in _SEM:
        text, model, _meta = gen.foundation_text(int(seed_used))
        if text != t_fd_text[0]:
            raise ValueError(f"foundation_text({seed_used}) differs from the raw foundation of {seed}")
        _SEM[seed] = fg_audit.FGSem(SimpleNamespace(foundation=Foundation(text), model=model))
    ok, _why = _SEM[seed].locally_valid(list(t.ehyps), t.stmt)
    return bool(ok)


def work(args):
    raw, group, seed, seed_used = args
    raw = Path(raw)
    files = sorted((raw / "mm" / group / str(seed)).glob("*.mm"))
    fd = foundation(raw, group, str(seed))
    prefix = fd.text.decode("ascii")
    t_fd_text[0] = fd.text
    out = []
    for f in files:
        text = f.read_text()
        name = f.stem.split("-", 1)[1]
        res = {"file": f"{group}/{seed}/{f.name}", "name": name}
        if not text.startswith(prefix):
            res["error"] = "foundation prefix mismatch"
            out.append(res)
            continue
        blocks = parse_blocks(text[len(prefix):])
        t, v = kernel_verdict(fd, blocks)
        if t is None:
            res["error"] = v
            out.append(res)
            continue
        res.update(kernel=v.status, reason=v.reason, n_dv=len(t.dv), n_ehyps=len(t.ehyps),
                   cites=any(x.startswith("thm.") for x in t.proof), empty=not t.proof,
                   hyp_cited=any(x.startswith("h.") for x in t.proof))
        if t.proof:
            tr = mmdiff.run_tools(text)
            res["mmverify"], res["knife"] = tr["mmverify"][2], tr["knife"][2]
        if name.startswith("t1-"):
            res["semantic"] = semantic(str(seed), t, seed_used)
        if group == "T9":
            frames = [tuple(e for (_l, e) in ax.ehyps) for ax in fd.axioms] + [tuple(b["ehyps"]) for b in blocks]
            res["dup_ehyp_frame"] = any(len(set(fr)) != len(fr) for fr in frames)
        out.append(res)
    return group, seed, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="units per group (0 = all)")
    a = ap.parse_args()
    raw = Path(a.raw)
    rows = collections.defaultdict(list)
    for ln in open(raw / "cases.jsonl"):
        r = json.loads(ln)
        rows[(r["group"], str(r["seed"]))].append(r)
    res = json.loads((raw / "result.json").read_text())
    used = {k: v.get("seed_used") for k, v in res["seeds"]["foundations"].items()}
    units = []
    for group in ("T1", "T6", "T9"):
        seeds = sorted(p.name for p in (raw / "mm" / group).iterdir())
        if a.limit:
            seeds = seeds[: a.limit]
        units += [(str(raw), group, s, used.get(f"{group}:{s}")) for s in seeds]
    per = {}
    with mp.Pool(a.procs) as pool:
        for group, seed, out in pool.imap_unordered(work, units):
            per[(group, seed)] = out
    # ---- join with the runner's rows and recompute
    C = collections.Counter()
    mism, examples = collections.Counter(), []
    for (group, seed), files in sorted(per.items()):
        rs = rows[(group, seed)]
        if group == "T1":
            t1 = [r for r in rs if r["t"] == "T1"]
            t1b = {r["ci"]: r for r in rs if r["t"] == "T1b"}
            t2 = [r for r in rs if r["t"] == "T2"]
            t3 = [r for r in rs if r["t"] == "T3a"]
            fi = {"t1": [f for f in files if f["name"].startswith("t1-")],
                  "t2": [f for f in files if f["name"].startswith("t2-")],
                  "t3": [f for f in files if f["name"].startswith("t3-")]}
            pairs = list(zip(t1, fi["t1"])) + list(zip(t2, fi["t2"])) + list(zip(t3, fi["t3"]))
            if (len(t1), len(t2), len(t3)) != tuple(len(fi[k]) for k in ("t1", "t2", "t3")):
                mism["row_file_count"] += 1
        else:
            pairs = list(zip(rs, files))
            if len(rs) != len(files):
                mism["row_file_count"] += 1
        for r, f in pairs:
            if "error" in f:
                mism["parse_error"] += 1
                examples.append((f["file"], f["error"]))
                continue
            if r.get("status") != f["kernel"] or r.get("reason") != f["reason"]:
                mism["kernel_vs_row"] += 1
                examples.append((f["file"], r.get("status"), f["kernel"]))
            if "mmverify" in r and r["mmverify"] is not None and "mmverify" in f and \
                    (r["mmverify"], r["knife"]) != (f["mmverify"], f["knife"]):
                mism["tools_vs_row"] += 1
                examples.append((f["file"], (r["mmverify"], r["knife"]), (f["mmverify"], f["knife"])))
            t = r["t"]
            acc = f["kernel"] == "ACCEPT"
            mv, kn = f.get("mmverify"), f.get("knife")
            for tool in (mv, kn):
                if tool in ("crash", "timeout"):
                    C[f"{t}:tool_crash"] += 1
            if t == "T1":
                C["T1:n"] += 1
                C["T1a_fail"] += not acc
                C["T1b_fail"] += not (mv == "accept" and kn == "accept")
                C["T1d_fail"] += not f.get("semantic", False)
                C["T1:dv"] += f["n_dv"] > 0 and seed != "F0"
                C["T1:citing"] += f["cites"]
                b = t1b.get(r["ci"])
                if b and (b["mmverify"], b["knife"]) != (mv, kn):
                    mism["t1b_row"] += 1
            elif t == "T2":
                op = r["op"]
                C[f"T2:{op}"] += 1
                if op in ALLOWED:
                    C["T2a_fail"] += not (f["kernel"] == "REJECT" and f["reason"] in ALLOWED[op])
                    C["T2:fixed_class_tools_accept"] += (mv == "accept" and kn == "accept")
                else:
                    C["T2b_fail"] += not (mv == kn and (mv == "accept") == acc)
            elif t == "T3a":
                C["T3a:n"] += 1
                C["T3a_fail"] += not (f["reason"] == "forward_or_self_reference")
                C["T3a_tools_fail"] += (mv == "accept" or kn == "accept" or mv is None)
            else:                                           # T6 / T9
                if r["status"] == "UNKNOWN":
                    C[f"{t}:unknown"] += 1
                    continue
                if f["empty"]:
                    C[f"{t}:empty"] += 1
                    C[f"{t}_fail"] += f["reason"] != "final_stack"
                    continue
                C[f"{t}:compared"] += 1
                C[f"{t}:accept"] += acc
                if acc:
                    C[f"{t}:accept_dv"] += f["n_dv"] > 0
                    C[f"{t}:accept_conditional"] += f["n_ehyps"] > 0
                    C[f"{t}:accept_citing"] += f["cites"]
                    C[f"{t}:accept_hyp_cited"] += f["hyp_cited"]
                else:
                    C[f"{t}:reason:{f['reason']}"] += 1
                knife_only = t == "T9" and f.get("dup_ehyp_frame", False)
                C[f"{t}:knife_only"] += knife_only
                if knife_only != r.get("knife_only", False):
                    mism["knife_only_vs_row"] += 1
                ok = (kn == "accept") == acc if knife_only else (mv == "accept") == (kn == "accept") == acc
                C[f"{t}_fail"] += not ok
                C[f"{t}:mmverify_split"] += knife_only and (mv == "accept") != (kn == "accept")
    out = {"raw": str(raw), "counts": dict(sorted(C.items())), "mismatches_vs_rows": dict(mism),
           "examples": examples[:40], "units": len(per)}
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
    print(json.dumps({k: v for k, v in out.items() if k != "examples"}, indent=1))
    print("examples", examples[:10])


if __name__ == "__main__":
    main()

"""Aggregate H2 results (mean and 95% t-interval over seeds via clr.metrics.mean_ci) and print markdown tables.

usage: python analyze.py [section ...]     sections: drift facts saturation general persist growth
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..", "..", "src")))
from clr.metrics import mean_ci  # noqa: E402

RES = os.path.join(_HERE, "results")


def ci(vals, fmt="{:.3f}"):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return "n/a"
    m, lo, hi = mean_ci(vals)
    if len(vals) == 1:
        return fmt.format(m) + " (n=1)"
    return (fmt + " [" + fmt + ", " + fmt + "]").format(m, lo, hi) + ("" if len(vals) == 3 else f" (n={len(vals)})")


def load(pattern):
    out = []
    for p in sorted(glob.glob(os.path.join(RES, pattern))):
        with open(p) as f:
            out.append((p, json.load(f)))
    return out


def drift():
    print("\n### E5-A addressing drift / retention on random facts (T=300 tasks x 10 facts, N=16384)\n")
    rows = defaultdict(lambda: defaultdict(list))
    for p, d in load("drift_A_s*.json"):
        for name, r in d["result"].items():
            last = r["probe_log"][-1]
            rows[name]["acc"].append(r["summary"]["acc_final"])
            rows[name]["learn"].append(r["summary"]["learning_acc"])
            rows[name]["bit"].append(last.get("frac_bit_identical", float("nan")))
            rows[name]["maxd"].append(last.get("max_abs_diff", float("nan")))
            rows[name]["addr"].append(last.get("frac_addr_changed", float("nan")))
            rows[name]["n"].append(last.get("n_probes", 0))
    print("| learner | final mean R^2 | just-trained R^2 | frac recorded probes bit-identical | max abs diff | "
          "frac probes with changed top-k set |")
    print("|---|---|---|---|---|---|")
    for name, r in rows.items():
        print(f"| {name} | {ci(r['acc'])} | {ci(r['learn'])} | {ci(r['bit'], '{:.4f}')} | "
              f"{ci(r['maxd'], '{:.2e}')} | {ci(r['addr'])} |")
    print("\n### E5-B value rows changed outside the batch footprint per optimizer step (N=16384, footprint<=80)\n")
    agg = defaultdict(list)
    for p, d in load("drift_B_s*.json"):
        for k, v in d["result"].items():
            agg[k].append(v["mean_offfoot_rows_changed"])
    for k, v in agg.items():
        print(f"- {k}: {ci(v, '{:.1f}')}")
    print("\n### E5-C batch-composition dependence of the read path\n")
    agg = defaultdict(lambda: defaultdict(list))
    for p, d in load("drift_C_s*.json"):
        for k, v in d["result"].items():
            for kk, vv in v.items():
                agg[k][kk].append(vv)
    for k, v in agg.items():
        print(f"- {k}: " + ", ".join(f"{kk}={ci(vv, '{:.2e}')}" for kk, vv in v.items()))
    print("\n### E5-D null-space-projected query updates (32 protected probes, 200 updates of 5% norm)\n")
    agg = defaultdict(lambda: defaultdict(list))
    marg = defaultdict(list)
    for p, d in load("drift_D_s*.json"):
        for tr in d["result"]["trajectory"]:
            for kk, vv in tr.items():
                agg[tr["updates"]][kk].append(vv)
        for kk, vv in d["result"]["margins"].items():
            marg[kk].append(vv)
    for u, v in sorted(agg.items()):
        print(f"- after {u} updates: " + ", ".join(f"{kk}={ci(vv, '{:.2e}')}" for kk, vv in v.items()
                                                    if kk != "updates"))
    print("- top-k margin distribution: " + ", ".join(f"{kk}={ci(vv, '{:.2e}')}" for kk, vv in marg.items()))


def facts():
    print("\n### E1 random facts at scale\n")
    rows = defaultdict(lambda: defaultdict(list))
    for p, d in load("facts_*.json"):
        if "_maskgate" in p or "_tune" in p:
            key = (d["args"]["learner"] + ("+maskgate" if "_maskgate" in p else ""), d["args"]["tasks"],
                   d["args"]["facts_per_task"], d["args"]["n_sub"])
        else:
            key = (d["args"]["learner"], d["args"]["tasks"], d["args"]["facts_per_task"], d["args"]["n_sub"])
        r = rows[key]
        last = d["probe_log"][-1]
        r["recall"].append(d["recall"]["recall@0.1"])
        r["recall_first"].append(d["recall"]["recall_first10pct_tasks@0.1"])
        r["recall_last"].append(d["recall"]["recall_last10pct_tasks@0.1"])
        r["bit"].append(last.get("frac_bit_identical"))
        r["nprobe"].append(last.get("n_probes"))
        r["maxd"].append(last.get("max_abs_diff"))
        res = d["resources"][-1]
        r["bytes"].append(res.get("persistent_bytes"))
        r["bytes_sparse"].append(res.get("persistent_bytes_sparse", res.get("persistent_bytes")))
        r["active"].append(res.get("active_flops"))
        r["banks"].append(res.get("n_banks", 1))
        r["wall"].append(d["wall_s"])
    print("| learner | T x m (facts) | N/bank | recall@0.1 all | first 10% tasks | last 10% tasks | protected/recorded "
          "probes (checked) | bit-identical | max abs diff | persistent MB (dense / used) | active FLOPs/query | banks |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for (ln, T, m, ns), r in sorted(rows.items(), key=lambda kv: (kv[0][1] * kv[0][2], kv[0][0])):
        print(f"| {ln} | {T}x{m} ({T * m}) | {ns * ns} | {ci(r['recall'])} | {ci(r['recall_first'])} | "
              f"{ci(r['recall_last'])} | {ci(r['nprobe'], '{:.0f}')} | {ci(r['bit'], '{:.4f}')} | "
              f"{ci(r['maxd'], '{:.1e}')} | {ci([b / 1e6 for b in r['bytes']], '{:.2f}')} / "
              f"{ci([b / 1e6 for b in r['bytes_sparse']], '{:.2f}')} | {ci(r['active'], '{:.0f}')} | "
              f"{ci(r['banks'], '{:.1f}')} |")


def saturation():
    print("\n### E2 saturation (single bank N=4096, tasks of 10 random facts, load up to 1.2 N facts)\n")
    rows = defaultdict(lambda: defaultdict(list))
    curves = defaultdict(list)
    for p, d in load("saturation_n64_*_s*.json"):
        for r in d:
            key = (r["weights"], r["heads"], r["k"], r["mode"])
            last = r["rows"][-1]
            rows[key]["durable"].append(last["durable"] / r["N"])
            rows[key]["bit"].append(r["n_bit_identical"] / max(1, r["n_protected"]))
            rows[key]["maxd"].append(r["max_abs_diff_protected"])
            rows[key]["neff"].append(r["usage"]["N_eff_participation"] / r["N"])
            rows[key]["rho"].append(last["rho"])
            rows[key]["maxV"].append(last["max_abs_V"])
            # load at which per-task not-learned fraction first exceeds 0.5 (5-task moving average)
            nl = np.array([x["not_learned"] for x in r["rows"]])
            sm = np.convolve(nl, np.ones(5) / 5, mode="same")
            j = int(np.argmax(sm > 0.5)) if (sm > 0.5).any() else len(sm) - 1
            rows[key]["load50"].append(r["rows"][j]["facts_seen"] / r["N"])
            rows[key]["log2pat"].append(r["log2_addressing_patterns_upper"])
            curves[key].append([(x["rho"], x["rho_eff"], x["blocked"], x["not_learned"]) for x in r["rows"]])
    print("| weights | H x k | mode | durable facts / N | theory D(1.2N)/N (uniform, independent) | bit-identical "
          "frac | max abs diff | load (facts/N) at 50% unlearnable | final nominal rho | N_eff/N | max abs V | "
          "log2 #addressing patterns |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key, r in sorted(rows.items()):
        m = key[1] * key[2]
        u = np.linspace(0, 1.2 * m, 20001)
        th = float(np.trapezoid(1 - (1 - np.exp(-u)) ** m, u) / m)
        print(f"| {key[0]} | {key[1]}x{key[2]} | {key[3]} | {ci(r['durable'])} | {th:.3f} | {ci(r['bit'], '{:.4f}')} | "
              f"{ci(r['maxd'], '{:.1e}')} | {ci(r['load50'], '{:.2f}')} | {ci(r['rho'])} | {ci(r['neff'])} | "
              f"{ci(r['maxV'], '{:.1f}')} | {r['log2pat'][0]:.0f} |")
    # blocked vs rho_eff vs theory (bitwise, softmax, 2x4)
    print("\nBlocked-rate vs usage-weighted locked fraction (bitwise): measured blocked vs rho_eff^m and nominal rho^m")
    for key in sorted(curves):
        if key[3] != "bitwise":
            continue
        m = key[1] * key[2]
        allc = np.array([c for s in curves[key] for c in s])
        for lo, hi in [(0.3, 0.4), (0.5, 0.6), (0.7, 0.8), (0.85, 0.95)]:
            sel = (allc[:, 0] >= lo) & (allc[:, 0] < hi)
            if sel.sum() == 0:
                continue
            rho, rhoe, bl, nl = allc[sel].mean(0)
            print(f"- {key[0]} {key[1]}x{key[2]} nominal rho in [{lo},{hi}): blocked={bl:.4f}, not_learned={nl:.4f},"
                  f" rho^m={rho ** m:.4f}, rho_eff={rhoe:.3f}")


def general():
    print("\n### E3 generalisation / plasticity / transfer\n")
    rows = defaultdict(lambda: defaultdict(list))
    for p, d in load("general_*_s[0-9].json") + load("general_*_s[0-9]_regiongate.json"):
        a = d["args"]
        key = (a["stream"], a["learner"] + ("+regiongate" if "_regiongate" in p else ""))
        s = d["summary"]
        r = rows[key]
        for k in ("acc_final", "acc_final_min", "learning_acc", "forgetting_mean", "forgetting_max",
                  "plasticity_late_vs_fresh", "fwt_vs_fresh_zero_shot", "zero_shot_mean"):
            r[k].append(s.get(k))
        r["heldout"].append(d.get("heldout_mean"))
        r["direct"].append(d.get("heldout_direct_fresh_mean"))
        r["bytes"].append(d["resources"].get("persistent_bytes"))
        r["active"].append(d["resources"].get("active_flops"))
        last = d["probe_log"][-1] if d["probe_log"] else {}
        r["bit"].append(last.get("frac_bit_identical") if last.get("n_probes") else None)
        r["nprobe"].append(last.get("n_probes"))
        if d.get("psm"):
            r["cert"].append(d["psm"]["certified_frac_mean"])
            r["route"].append(d["psm"]["routing_own_mass_mean"])
            r["banks"].append(d["resources"].get("n_banks"))
    for stream in ("comp", "ci", "mech"):
        ks = [k for k in rows if k[0] == stream]
        if not ks:
            continue
        print(f"\n**{stream}**\n")
        print("| learner | final mean score | final min | just-trained | forgetting mean / max | late plasticity vs "
              "fresh | FWT vs fresh zero-shot | held-out combos (zero-shot) | direct fresh on held-out | "
              "bytes (MB) | active FLOPs | protected probes bit-identical | certified test frac | routing own-mass | "
              "banks |")
        print("|" + "---|" * 15)
        for k in sorted(ks):
            r = rows[k]
            print(f"| {k[1]} | {ci(r['acc_final'])} | {ci(r['acc_final_min'])} | {ci(r['learning_acc'])} | "
                  f"{ci(r['forgetting_mean'])} / {ci(r['forgetting_max'])} | {ci(r['plasticity_late_vs_fresh'])} | "
                  f"{ci(r['fwt_vs_fresh_zero_shot'])} | {ci(r['heldout'])} | {ci(r['direct'])} | "
                  f"{ci([b / 1e6 for b in r['bytes'] if b], '{:.2f}')} | {ci(r['active'], '{:.0f}')} | "
                  f"{ci(r['bit'], '{:.4f}')} | {ci(r['cert'])} | {ci(r['route'])} | {ci(r['banks'], '{:.1f}')} |")


def persist():
    print("\n### E4 persistence\n")
    for p, d in load("persist_s*.json"):
        for s in ("facts", "ci"):
            r = d.get(s, {})
            p1 = r.get("process1", {})
            line = f"- seed {d['seed']} {s}: probes={r.get('n_probes')}, banks={r.get('n_banks')}, "
            line += ", ".join(f"{k}: {v.get('bit_identical')}/{v.get('n')} sha={v.get('sha_match')}"
                              for k, v in p1.items() if isinstance(v, dict) and "bit_identical" in v)
            if "after_continue" in p1:
                line += f"; after {p1['after_continue']['tasks']} more tasks in process 1: " \
                        f"{p1['after_continue']['bit_identical']}/{p1['after_continue']['n']}"
            p2 = r.get("process2_after_continued_learning", {})
            if p2:
                line += f"; process 2: {p2.get('one_batch', {}).get('bit_identical')}/{p2.get('one_batch', {}).get('n')}"
            t = r.get("tampered_1ulp", {})
            line += (f"; 1-ulp tamper of one locked value: probe check {t.get('one_batch', {}).get('bit_identical')}/"
                     f"{t.get('one_batch', {}).get('n')} identical; detected by locked-state digest: "
                     f"{r.get('tamper_detected_by_digest')}; digest equal in fresh process: "
                     f"{r.get('digest_match_process1')}; wrong address map refused: {r.get('wrong_address_map_refused')}")
            print(line)


def growth():
    print("\n### E6 growth vs novelty (recurring jittered facts: 50 base sets x 10 facts, T=1000)\n")
    rows = defaultdict(lambda: defaultdict(list))
    for p, d in load("growth_*_s*.json"):
        key = (d["args"]["policy"], d["args"]["sigma"])
        g = d["growth"]
        r = rows[key]
        r["locked_final"].append(g[-1]["locked"])
        r["locked_at_P"].append(g[0]["locked"])          # after 50 tasks = one pass over all novel sets
        r["written_final"].append(g[-1]["written"])
        r["bytes_sparse_final"].append(g[-1]["bytes_sparse"] / 1e6)
        r["acc"].append(d["summary"]["acc_final"])
        r["banks"].append(g[-1]["banks"])
        r["protected"].append(g[-1]["protected"])
        r["bit"].append(g[-1]["bit_ok"])
        r["ratio"].append(g[-1]["locked"] / max(1, g[0]["locked"]))
        r["pratio"].append(g[-1]["protected"] / max(1, g[0]["protected"]))
    print("| policy | sigma | locked slots after 1 pass (50 tasks) | locked after 1000 tasks | ratio (20x more "
          "experience) | written slots | used MB | protected probes | protected ratio (1000 vs 50 tasks) | bit-identical | final mean R^2 | banks |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k, r in sorted(rows.items()):
        print(f"| {k[0]} | {k[1]} | {ci(r['locked_at_P'], '{:.0f}')} | {ci(r['locked_final'], '{:.0f}')} | "
              f"{ci(r['ratio'], '{:.2f}')} | {ci(r['written_final'], '{:.0f}')} | {ci(r['bytes_sparse_final'], '{:.2f}')}"
              f" | {ci(r['protected'], '{:.0f}')} | {ci(r['pratio'], '{:.1f}')} | {ci(r['bit'], '{:.4f}')} | {ci(r['acc'])} | "
              f"{ci(r['banks'], '{:.1f}')} |")


def nines():
    """Total bitwise probe re-evaluations of PSM-bitwise protected probes across all experiments, failures, and the
    exact one-sided 95% upper bound on the per-evaluation failure rate with 0 failures (1 - 0.05^(1/n))."""
    n = fail = 0
    by = defaultdict(lambda: [0, 0])

    def add(src, checked, ok):
        nonlocal n, fail
        n += checked
        fail += checked - ok
        by[src][0] += checked
        by[src][1] += checked - ok
    for p, d in load("drift_A_s*.json"):
        for rec in d["result"]["PSM-bitwise"]["probe_log"]:
            add("E5-A", rec.get("n_checked", 0), rec.get("n_bit_identical", 0))
    for p, d in load("facts_psm_bitwise*.json"):
        for rec in d["probe_log"]:
            add("E1", rec.get("n_checked", 0), rec.get("n_bit_identical", 0))
    for p, d in load("general_*_psm_bitwise_s*.json"):
        for rec in d["probe_log"]:
            add("E3", rec.get("n_checked", 0), rec.get("n_bit_identical", 0))
    for p, d in load("growth_*_s*.json"):
        if d["args"]["policy"] == "none":
            continue
        for rec in d["probe_log"]:
            add("E6", rec.get("n_checked", 0), rec.get("n_bit_identical", 0))
    for p, d in load("saturation_n64_*_s*.json"):
        for r in d:
            if r["mode"] == "bitwise":
                add("E2", r["n_protected"], r["n_bit_identical"])
    for p, d in load("persist_s*.json"):
        for sname in ("facts", "ci"):
            r = d.get(sname, {})
            for key in ("process1", "process2_after_continued_learning"):
                for kk, v in r.get(key, {}).items():
                    if isinstance(v, dict) and "bit_identical" in v:
                        add("E4", v["n"], v["bit_identical"])
    ub = 1 - 0.05 ** (1 / n) if n and fail == 0 else float("nan")
    print(f"\n### Bitwise probe re-evaluations (PSM-bitwise): total {n}, failures {fail}, "
          f"one-sided 95% upper bound on per-evaluation failure rate {ub:.2e}")
    for k, (c, f) in sorted(by.items()):
        print(f"- {k}: {c} evaluations, {f} failures")


if __name__ == "__main__":
    secs = sys.argv[1:] or ["drift", "facts", "saturation", "general", "persist", "growth", "nines"]
    for s in secs:
        globals()[s]()

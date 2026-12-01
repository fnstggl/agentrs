"""R7 report: gated multi-cycle consolidation arms vs frozen Ornith and vs each other (CAM Live's paired statistics:
cluster bootstrap and sign-flip p over worlds). Reads each arm's state.json, eval_c*/ (candidates, validation +
held-out), eval_final/ (final accepted adapters, all features) and the shared eval_frozen/.

    python gated_report.py --root experiments/pathA/gated --arms replay_all replay_gate anchor_all --md OUT.md
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import cam_reuse  # noqa: E402,F401
from lc_report import boot_ci, signflip_p  # noqa: E402


def rows(d: Path):
    p = d / "summaries.jsonl"
    if not p.exists():
        return []
    out = []
    for l in open(p):
        r = json.loads(l)
        r["role"] = json.loads(r["extra"]["tag"]).get("role", "")
        out.append(r)
    return out


def metrics(rs):
    if not rs:
        return {}
    dec = sum(r["decisions"] for r in rs) or 1
    fb = defaultdict(int)
    for r in rs:
        for k, v in r["extra"].get("feedback", {}).items():
            fb[k] += v
    valid = max(1, fb["actions"] - sum(v for k, v in fb.items() if k.startswith("invalid_")))
    return {"n": len(rs), "return": mean(r["verified_return"] for r in rs),
            "achieved": mean(float(r["achieved"]) for r in rs),
            "invalid_per_dec": sum(r["extra"]["invalid"] for r in rs) / dec,
            "violations_per_valid": fb["violations"] / valid,
            "after_failure_violation": fb["after_failure_violation"] / max(1, fb["after_failure"]),
            "no_call": fb["invalid_no_tool_call"] / dec, "bad_variant": fb["invalid_unknown_variant"] / dec}


def by_world(rs, key="verified_return"):
    w = defaultdict(list)
    for r in rs:
        w[r["world"]].append(float(r[key]))
    return {k: mean(v) for k, v in w.items()}


def paired(a, b, key="verified_return"):
    A, B = by_world(a, key), by_world(b, key)
    ws = sorted(set(A) & set(B))
    d = [A[w] - B[w] for w in ws]
    if not d:
        return "n/a"
    lo, hi = boot_ci(d)
    return f"{mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}] p={signflip_p(d):.3f}"


def role(rs, roles):
    return [r for r in rs if r["role"][:1] in roles]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--md", required=True)
    a = ap.parse_args()
    root = Path(a.root)
    frozen = rows(root / "shared" / "eval_frozen")
    L = ["# R7 - gated multi-cycle consolidation", "",
         "Paired by world (8 worlds); mean difference, 95% cluster-bootstrap CI, sign-flip p. Return = verified "
         "discounted return (gamma 0.9). H = held-out features (never used for any decision), V = validation "
         "features (the gate's only input), L = lifetime features (retention after all cycles).", ""]
    # ---- final evaluation
    L += ["## Final accepted adapters (fresh evaluation, all features x 3 replicates)", "",
          "| arm | H return | H achieved | H vs frozen | L (retention) vs frozen | V vs frozen | invalid/decision | "
          "violations/valid action | violation right after a failure |", "|---|---|---|---|---|---|---|---|---|"]
    fm = metrics(role(frozen, "H"))
    L.append(f"| frozen Ornith | {fm['return']:.3f} | {fm['achieved']:.2f} | - | - | - | "
             f"{metrics(frozen)['invalid_per_dec']:.3f} | {metrics(frozen)['violations_per_valid']:.3f} | "
             f"{metrics(frozen)['after_failure_violation']:.3f} |")
    finals = {}
    for arm in a.arms:
        fr = rows(root / arm / "eval_final")
        finals[arm] = fr
        if not fr:
            L.append(f"| {arm} | (not finished) |||||||| ")
            continue
        m, mh = metrics(fr), metrics(role(fr, "H"))
        L.append(f"| {arm} | {mh['return']:.3f} | {mh['achieved']:.2f} | {paired(role(fr, 'H'), role(frozen, 'H'))} | "
                 f"{paired(role(fr, 'L'), role(frozen, 'L'))} | {paired(role(fr, 'V'), role(frozen, 'V'))} | "
                 f"{m['invalid_per_dec']:.3f} | {m['violations_per_valid']:.3f} | {m['after_failure_violation']:.3f} |")
    base = a.arms[0]
    if finals.get(base):
        L += ["", f"Arm vs {base} (held-out return; achieved):", ""]
        for arm in a.arms[1:]:
            if finals.get(arm):
                L.append(f"- {arm} - {base}: return {paired(role(finals[arm], 'H'), role(finals[base], 'H'))}; "
                         f"achieved {paired(role(finals[arm], 'H'), role(finals[base], 'H'), 'achieved')}; "
                         f"retention {paired(role(finals[arm], 'L'), role(finals[base], 'L'))}")
    # ---- per cycle
    L += ["", "## Per cycle", "",
          "Accepted = the adapter each world carries after the cycle (its held-out score is from the evaluation "
          "made when it was a candidate). Latest update = candidate c_b minus the previously accepted adapter on "
          "held-out features (the gate never sees them).", "",
          "| arm | cycle | accepted (gate would accept) | accepted H return | candidate H return | latest update vs "
          "previous accepted (H) | candidate vs frozen (H) | candidate invalid/decision | candidate violations/valid |"
          " gate decision agrees with H sign |", "|---|---|---|---|---|---|---|---|---|---|"]
    for arm in a.arms:
        st_p = root / arm / "state.json"
        if not st_p.exists():
            continue
        st = json.load(open(st_p))
        ev = {"frozen": frozen}
        for b in range(st.get("cycles_done", 0)):
            ev[f"c{b}"] = rows(root / arm / f"eval_c{b}")
        acc_name = {w: "frozen" for w in st["accepted"]}
        for b in range(st.get("cycles_done", 0)):
            dec = st["decisions"][str(b)]
            cand_h = role(ev[f"c{b}"], "H")
            prev_rows = []
            for w, n in acc_name.items():
                prev_rows += [r for r in role(ev[n], "H") if str(r["world"]) == w]
            agree = []
            cb, pb = by_world(cand_h), by_world(prev_rows)
            for w, d in dec.items():
                if int(w) in cb and int(w) in pb and cb[int(w)] != pb[int(w)]:
                    agree.append(d["gate_would_accept"] == (cb[int(w)] > pb[int(w)]))
            for w, d in dec.items():
                if d["accepted"]:
                    acc_name[w] = f"c{b}"
            acc_rows = []
            for w, n in acc_name.items():
                acc_rows += [r for r in role(ev[n], "H") if str(r["world"]) == w]
            mc = metrics(ev[f"c{b}"])
            L.append(f"| {arm} | {b} | {sum(d['accepted'] for d in dec.values())} "
                     f"({sum(d['gate_would_accept'] for d in dec.values())}) | {mean(r['verified_return'] for r in acc_rows):.3f} | "
                     f"{mean(r['verified_return'] for r in cand_h):.3f} | {paired(cand_h, prev_rows)} | "
                     f"{paired(cand_h, role(frozen, 'H'))} | {mc['invalid_per_dec']:.3f} | {mc['violations_per_valid']:.3f} | "
                     f"{sum(agree)}/{len(agree)} |")
    # ---- probe
    L += ["", "## Capability probe (final accepted adapters; R5 probe)", "", "| arm | task accuracy | tool calls valid | "
          "KL drift (nats/token) |", "|---|---|---|---|"]
    for arm in a.arms:
        p = root / arm / "probe.json"
        if p.exists():
            pr = json.load(open(p))
            ad = [v for k, v in pr.items() if k != "base"]
            L.append(f"| {arm} | {mean(v['task_acc'] for v in ad):.3f} (base {pr['base']['task_acc']:.3f}) | "
                     f"{mean(v['tool_ok'] for v in ad):.2f} (base {pr['base']['tool_ok']:.2f}) | "
                     f"{mean(v['kl_drift'] for v in ad):.4f} |")
    Path(a.md).write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

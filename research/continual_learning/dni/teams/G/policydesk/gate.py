"""Environment-side Stage-0 driver: prepare a world's files, grade reader predictions, summarise gates.

  python -m policydesk.gate prepare --world 0 --dir runs/w0
  python -m policydesk.gate grade --world 0 --dir runs/w0 --preds runs/w0/preds_oracle_SmolLM2-360M.jsonl

`prepare` writes (all under the gitignored runs/ folder):
  env_tests.jsonl   environment-only items with gold answers and metadata (never given to a model process)
  views.jsonl       stripped views (id, prompt, answer type, valid strings / grammar), families round-robin ordered
  manual.txt        the public system text: manual + action grammar (identical for every arm)
  oracle.txt        the A* ceiling's extra system text: the world's true hidden policy (privileged; A* only)
"""
from __future__ import annotations

import argparse
import collections
import json
import os

from .stream import make_stream
from .testsets import grade, make_tests, view
from .world import ACTION_GRAMMAR, CANARY, make_world, manual_text, oracle_text

N1 = ["TA", "TB", "TC"]
N2 = ["C1", "C2"]
N3 = ["X1", "X2", "X3", "X4"]
FAMS = N1 + N2 + N3 + ["F"]


def build(seed: int):
    w = make_world(seed)
    st = make_stream(w)
    tests = make_tests(w, {e["case"]["cid"] for e in st})
    return w, st, tests


def prepare(seed: int, d: str) -> None:
    os.makedirs(d, exist_ok=True)
    w, st, tests = build(seed)
    with open(os.path.join(d, "env_tests.jsonl"), "w") as f:
        for it in tests:
            f.write(json.dumps({**it, "canary": CANARY}) + "\n")
    byfam = collections.defaultdict(list)
    for it in tests:
        byfam[it["family"]].append(it)
    order = []
    for i in range(max(len(v) for v in byfam.values())):
        for fam in FAMS:
            if i < len(byfam[fam]):
                order.append(byfam[fam][i])
    with open(os.path.join(d, "views.jsonl"), "w") as f:
        for it in order:
            f.write(json.dumps({**view(it), "canary": CANARY}) + "\n")
    open(os.path.join(d, "manual.txt"), "w").write(manual_text(w) + "\n\n" + ACTION_GRAMMAR + "\n")
    open(os.path.join(d, "oracle.txt"), "w").write(oracle_text(w) + "\n")
    print(f"prepared world {seed}: {len(tests)} items -> {d}")


def chance(item: dict) -> float:
    t = item["answer_type"]
    if t == "action":
        return 0.1
    if t == "lines3":
        return 0.001
    if t == "index":
        return 0.25
    if item["family"] == "X3":
        return item["x3_chance"]
    return 0.0


def _pmi(det: dict, strings: list, null_sum: list) -> str:
    sc = [float.fromhex(a) - float.fromhex(b) for a, b in zip(det["sum"], null_sum)]
    return strings[max(range(len(sc)), key=lambda i: (sc[i], -i))]


def pick(p: dict, it: dict, rule: str, null: dict):
    """Prediction under a shared scoring rule: pred (mean log-prob, the design's), pred_sum (sum), pmi (sum minus
    content-free sum)."""
    t = it["answer_type"]
    if t == "number" or rule == "pred":
        return p["pred"]
    if rule == "pred_sum":
        return p["pred_sum"]
    if t == "action":
        return _pmi(p, null["valid_actions"]["strings"], null["valid_actions"]["sum"])
    if t == "index":
        return _pmi(p, null["valid"]["strings"], null["valid"]["sum"])
    return [_pmi(d, null["valid_actions"]["strings"], null["valid_actions"]["sum"]) for d in p["lines"]]


def grade_preds(seed: int, preds_path: str, checkpoint: int = 1000, rule: str = "pred") -> dict:
    w, st, tests = build(seed)
    byid = {it["id"]: it for it in tests}
    preds = [json.loads(x) for x in open(preds_path) if x.strip()]
    null = json.load(open(preds_path + ".null.json")) if os.path.exists(preds_path + ".null.json") else {}
    per = collections.defaultdict(list)
    rows = []
    for p in preds:
        it = byid[p["id"]]
        pred = pick(p, it, rule, null)
        g = grade(w, it, pred, st, checkpoint)
        lab = next((t for t in it["tags"] if t.startswith("label-")), None)
        rows.append({"id": it["id"], "family": it["family"], "correct": g["correct"], "label": lab,
                     "per_line": g.get("per_line"), "cpu_s": p.get("cpu_s"), "chance": chance(it),
                     "entity_recall": "entity-recall" in it["tags"]})
        per[it["family"]].append(rows[-1])
    out = {"n_items": len(rows), "families": {}}
    for fam in FAMS:
        r = per.get(fam, [])
        if not r:
            continue
        d = {"n": len(r), "acc": sum(x["correct"] for x in r) / len(r),
             "chance": sum(x["chance"] for x in r) / len(r)}
        for lab in ("label-H", "label-F"):
            rr = [x for x in r if x["label"] == lab]
            if rr:
                d[lab] = {"n": len(rr), "acc": sum(x["correct"] for x in rr) / len(rr)}
        if fam == "C1":
            d["per_line"] = sum(x["per_line"] for x in r) / len(r)
        rg = [x for x in r if not x["entity_recall"]]
        if len(rg) < len(r):
            d["rule_generalisation_only"] = {"n": len(rg), "acc": sum(x["correct"] for x in rg) / max(1, len(rg))}
        out["families"][fam] = d
    for name, fams in (("N1", N1), ("N2", N2), ("N3", N3), ("N2uN3", N2 + N3)):
        r = [x for f in fams for x in per.get(f, [])]
        if r:
            out[name] = {"n": len(r), "acc": sum(x["correct"] for x in r) / len(r)}
    h = [x for f in N1 for x in per.get(f, []) if x["label"] == "label-H"]
    out["N1_H"] = {"n": len(h), "acc": sum(x["correct"] for x in h) / max(1, len(h))}
    out["cpu_s_per_item"] = sum(x["cpu_s"] or 0 for x in rows) / max(1, len(rows))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "grade"])
    ap.add_argument("--world", type=int, default=0)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--preds", default="")
    ap.add_argument("--rule", default="pred")
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare(a.world, a.dir)
    else:
        print(json.dumps(grade_preds(a.world, a.preds, rule=a.rule), indent=1))


if __name__ == "__main__":
    main()

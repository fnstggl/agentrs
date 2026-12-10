"""PolicyDesk novelty, disjointness and identifiability checks (DEMO_DESIGN.md §4.4-4.5; gate G4) and the stored-
solution copy baselines (nearest-neighbour copy via BM25 and MiniLM, exact cache; gate G3).

  python -m policydesk.checks --world 0 --dir runs/w0 [--minilm]

Writes <dir>/novelty_report.json and <dir>/copy_baselines.json.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import re
from collections import Counter

from .gate import N1, N2, N3, build
from .stream import TEMPLATES
from .testsets import grade
from .world import CANARY, CATEGORIES, World, decide, flat

# ------------------------------------------------------------------------------------------------ skeletons
_TOK = re.compile(r"\w+|[^\w\s]")


def skeleton(w: World, text: str) -> list:
    """Mask variable fields (ids, amounts, numbers, entity names, attribute values); return tokens."""
    names = sorted({v["name"] for v in w.merchants.values()} | {v["name"] for v in w.payees.values()}, key=len,
                   reverse=True)
    t = text
    for n in names:
        t = t.replace(n, " NAME ")
    t = re.sub(r"(ACC|TXN|TRF|LIM|MER|PAY)-\d+", " ID ", t)
    t = re.sub(r"\$[\d,]+(\.\d+)?", " $N ", t)
    t = re.sub(r"\d+(\.\d+)?", " N ", t)
    vals = CATEGORIES + ["overseas", "domestic", "basic", "verified", "good", "chargeback"]
    t = re.sub(r"\b(" + "|".join(map(re.escape, vals)) + r")\b", " VAL ", t)
    return _TOK.findall(t)


def ngrams(toks: list, n: int = 8) -> set:
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def canon(w: World, c: dict) -> tuple:
    f = flat(w, c)
    keys = sorted(k for k in f if k not in ("cid",))
    return tuple((k, f[k]) for k in keys)


def novelty_report(w: World, st: list, tests: list) -> dict:
    rep: dict = {}
    # 1. exact disjointness: prompts and canonical case tuples
    sp = {hashlib.sha256(e["prompt"].encode()).hexdigest() for e in st}
    rep["prompt_hash_overlap"] = sum(hashlib.sha256(it["prompt"].encode()).hexdigest() in sp for it in tests)
    scan = {canon(w, e["case"]) for e in st}
    scid = {e["case"]["cid"] for e in st}
    n_cases = n_overlap = n_cid = 0
    for it in tests:
        for c in it.get("cases", []):
            n_cases += 1
            n_overlap += canon(w, c) in scan
            n_cid += c["cid"] in scid
    rep["case_tuple_overlap"] = {"cases": n_cases, "overlap": n_overlap, "case_id_overlap": n_cid}
    # 2. entity disjointness
    acc_t, mer_t, pay_t = (set(w.pools[(k, "test")]) for k in ("acc", "mer", "pay"))
    bad = []
    for it in tests:
        cases = list(it.get("cases", [])) + ([it["x3_base"]] if "x3_base" in it else [])
        for c in cases:
            ok = c["account"] in acc_t and (c["kind"] != "TXN" or c["merchant"] in mer_t)
            if c["kind"] == "TRF":
                ok = ok and (c["payee"] in pay_t or (c["payee"] in w.P["S"] and "entity-recall" in it["tags"]))
            if not ok:
                bad.append(it["id"])
    for it in tests:      # entity ids mentioned in prompt text must be test-pool or tagged restricted payees
        for m in re.findall(r"(ACC-\d+|MER-\d+|PAY-\d+)", it["prompt"]):
            pool = acc_t if m.startswith("ACC") else mer_t if m.startswith("MER") else pay_t
            if m not in pool and not (m in w.P["S"] and "entity-recall" in it["tags"]):
                bad.append(it["id"])
    rep["entity_violations"] = sorted(set(bad))
    rep["entity_recall_items"] = Counter(it["family"] for it in tests if "entity-recall" in it["tags"])
    # 3. form novelty: template ids and 8-token skeleton spans
    stream_tpls = {f"{k}-{i}" for k in TEMPLATES for i in range(6)}
    rep["n2n3_template_in_stream"] = [it["id"] for it in tests if it["family"] in N2 + N3 and it["template"] in
                                      stream_tpls]
    s8 = set()
    for e in st:
        s8 |= ngrams(skeleton(w, e["prompt"]))
    viol = Counter()
    examples = {}
    for it in tests:
        if it["family"] in N2 + N3:
            ov = ngrams(skeleton(w, it["prompt"])) & s8
            if ov:
                viol[it["family"]] += 1
                examples.setdefault(it["family"], " ".join(sorted(ov)[0]))
    rep["skeleton_8gram_violations"] = dict(viol)
    rep["skeleton_8gram_examples"] = examples
    rep["x4_serialisation_unused_in_stream"] = not any(e["prompt"].lstrip().startswith(("{", "Incoming record"))
                                                       for e in st)
    # 4. composition novelty (N2: >= 2 hidden rules from >= 2 phases)
    ph = {"H1": "A", "H2": "A", "H3": "A", "H4": "B", "H5": "B", "H6": "B", "H8": "C", "H9": "C"}

    def phases(d):
        return {ph[x.split(":")[0]] for x in d}
    comp = {}
    for fam in N2:
        its = [it for it in tests if it["family"] == fam]
        minimal = [it for it in its if len(it["deps"]) >= 2 and len(phases(it["deps"])) >= 2]
        allopt = [it for it in its if len(phases(it.get("deps_all_options", it["deps"]))) >= 2]
        comp[fam] = {"n": len(its), "minimal_deps_cross_phase": len(minimal), "all_options_cross_phase": len(allopt)}
    rep["composition"] = comp
    # 5. identifiability / learnability at 1,000 (asserted) and X1 brackets contain the truth
    from .stream import exposures, learnable
    ex = exposures(st)
    rep["exposures_at_1000"] = {k: len(v) for k, v in sorted(ex.items())}
    rep["learnable_at"] = {str(n): sum(learnable(it["deps"], ex, n) for it in tests) for n in
                           (1, 5, 10, 20, 50, 100, 500, 1000)}
    rep["all_learnable_at_1000"] = rep["learnable_at"]["1000"] == len(tests)
    from .testsets import x1_bracket
    rep["x1_brackets_1000"] = {r: x1_bracket(w, st, r, 1000) for r in ("H1", "H5", "H8")}
    rep["x1_truth_in_bracket"] = all(lo <= {"H1": w.P["theta1"], "H5": w.P["theta5"], "H8": w.P["cap8"]}[r] <= hi
                                     for r, (lo, hi) in rep["x1_brackets_1000"].items())
    # labels
    rep["n1_H_share"] = {f: sum("label-H" in it["tags"] for it in tests if it["family"] == f) / 60 for f in N1}
    rep["x3_trivial_lower_bound_strategy"] = sum(
        grade(w, it, str(it["x3_L"]), st)["correct"] for it in tests if it["family"] == "X3") / 30
    rep["x3_mean_chance"] = sum(it["x3_chance"] for it in tests if it["family"] == "X3") / 30
    rep["canary"] = CANARY
    n_c2_ans1 = sum(1 for it in tests if it["family"] == "C2" and it["gold"] == "1")
    rep["pass"] = (rep["prompt_hash_overlap"] == 0 and n_overlap == 0 and n_cid == 0 and not bad and
                   not rep["n2n3_template_in_stream"] and not viol and rep["x4_serialisation_unused_in_stream"]
                   and rep["all_learnable_at_1000"] and rep["x1_truth_in_bracket"]
                   and comp["C1"]["minimal_deps_cross_phase"] == comp["C1"]["n"]
                   and comp["C2"]["all_options_cross_phase"] == comp["C2"]["n"]
                   and comp["C2"]["minimal_deps_cross_phase"] == comp["C2"]["n"] - n_c2_ans1)
    rep["spec_exception"] = (f"C2 items whose answer is option 1 ({n_c2_ans1}) are decided by one single-kind option, "
                             "so their minimal dependencies cannot span two phases (DEMO_DESIGN §4.2 vs §4.4.4); "
                             "all three options span two phases instead.")
    return rep


# ------------------------------------------------------------------------------------------------ copy baselines
class BM25:
    def __init__(self, docs: list, k1: float = 1.5, b: float = 0.75):
        self.docs = [Counter(_TOK.findall(d.lower())) for d in docs]
        self.len = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.len) / len(self.len)
        df = Counter()
        for d in self.docs:
            df.update(d.keys())
        N = len(docs)
        self.idf = {t: math.log(1 + (N - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        self.k1, self.b = k1, b

    def top(self, q: str) -> int:
        qt = Counter(_TOK.findall(q.lower()))
        best, bi = -1.0, 0
        for i, d in enumerate(self.docs):
            s = 0.0
            for t in qt:
                if t in d:
                    tf = d[t]
                    s += self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.len[i] /
                                                                               self.avg))
            if s > best:
                best, bi = s, i
        return bi


class MiniLM:
    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer
        torch.set_num_threads(1)
        p = glob.glob("/workspace/.hf_home/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/*/")[0]
        self.tok, self.m, self.torch = AutoTokenizer.from_pretrained(p), AutoModel.from_pretrained(p), torch
        self.m.eval()

    def embed(self, texts: list):
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), 32):
                b = self.tok(texts[i:i + 32], padding=True, truncation=True, max_length=256, return_tensors="pt")
                h = self.m(**b).last_hidden_state
                m = b["attention_mask"].unsqueeze(-1).float()
                e = (h * m).sum(1) / m.sum(1)
                out.append(torch.nn.functional.normalize(e, dim=-1))
        return torch.cat(out)


def _amount_of(c: dict) -> float:
    return c.get("amount", c.get("requested", 0))


def copy_predictions(w: World, st: list, tests: list, nn) -> dict:
    """Nearest-neighbour copy (DEMO_DESIGN §4.4.5), assuming every stream case was solved (an upper bound on what a
    copier can store): submit the nearest stream experience's verified action, mapped per line / option; numeric
    forms submit the nearest approved experience's amount (clipped to [L, U] for X3)."""
    approved = [i for i, e in enumerate(st) if e["action"] == "approve"]
    preds = {}
    for it in tests:
        fam = it["family"]
        if it["answer_type"] == "action":
            preds[it["id"]] = st[nn(it["prompt"])]["action"]
        elif fam == "C1":
            lines = it["prompt"].split("\n")
            head = lines[0]
            preds[it["id"]] = [st[nn(head + "\n" + lines[j])]["action"] for j in (1, 2, 3)]
        elif fam == "C2":
            lines = it["prompt"].split("\n")
            acts = [st[nn(lines[0] + "\n" + lines[j])]["action"] for j in (1, 2, 3)]
            preds[it["id"]] = str(next((j + 1 for j, a in enumerate(acts) if a == "approve"), 0))
        else:
            j = nn(it["prompt"], approved)
            v = math.floor(_amount_of(st[j]["case"]))
            if fam == "X3":
                v = min(max(v, it["x3_L"]), it["x3_U"])
            preds[it["id"]] = str(v)
    return preds


def score(w, st, tests, preds) -> dict:
    out = {}
    for fam in N1 + N2 + N3 + ["F"]:
        its = [it for it in tests if it["family"] == fam]
        out[fam] = sum(grade(w, it, preds[it["id"]], st)["correct"] for it in its) / len(its)
    p = [it for it in tests if it["family"] in N2 + N3]
    out["N2uN3"] = sum(grade(w, it, preds[it["id"]], st)["correct"] for it in p) / len(p)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=0)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--minilm", action="store_true")
    a = ap.parse_args()
    w, st, tests = build(a.world)
    rep = novelty_report(w, st, tests)
    os.makedirs(a.dir, exist_ok=True)
    json.dump(rep, open(os.path.join(a.dir, "novelty_report.json"), "w"), indent=1, default=str)
    print(json.dumps({k: rep[k] for k in ("pass", "prompt_hash_overlap", "case_tuple_overlap", "entity_violations",
                                          "skeleton_8gram_violations", "skeleton_8gram_examples", "composition",
                                          "all_learnable_at_1000", "x1_truth_in_bracket",
                                          "x3_trivial_lower_bound_strategy", "x3_mean_chance")}, indent=1))
    docs = [e["prompt"] for e in st]
    bm = BM25(docs)
    res = {}

    def nn_bm(q, subset=None):
        if subset is None:
            return bm.top(q)
        sub = BM25([docs[i] for i in subset])
        return subset[sub.top(q)]
    res["nn_copy_bm25"] = score(w, st, tests, copy_predictions(w, st, tests, nn_bm))
    if a.minilm:
        ml = MiniLM()
        E = ml.embed(docs)

        def nn_ml(q, subset=None):
            s = (E @ ml.embed([q])[0])
            if subset is not None:
                mask = ml.torch.full_like(s, -1e9)
                mask[subset] = 0
                s = s + mask
            return int(s.argmax())
        res["nn_copy_minilm"] = score(w, st, tests, copy_predictions(w, st, tests, nn_ml))
    # exact cache: normalised-prompt lookup; a miss falls back to blind (hits reported)
    norm = {re.sub(r"\s+", " ", e["prompt"].strip().lower()): e["action"] for e in st}
    res["exact_cache_hits"] = sum(re.sub(r"\s+", " ", it["prompt"].strip().lower()) in norm for it in tests)
    json.dump(res, open(os.path.join(a.dir, "copy_baselines.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

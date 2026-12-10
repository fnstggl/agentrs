"""Memory-system comparators of DEMO_DESIGN §5, as learner processes speaking the §6.1 protocol (JSON lines on
stdin / stdout). The LM weights stay frozen; all learning is in the memory, saved as `memory` files.

arms
  cache      exact normalised-prompt lookup of a verified action; on a miss, the frozen reader decides (blind)
  knn        kNN-vote, no LM: MiniLM-L6 embedding, k = 7, majority of verified actions (single-case items only)
  bm25       R1: top-k compact verified records by BM25 (k1 = 1.5, b = 0.75) in context, k in {4, 8}
  hybrid     R2: R1 fused with MiniLM cosine by reciprocal-rank fusion (RRF constant 60), k in {4, 8}
  rulenotes  R3: <= 12 IF-THEN lines verbalised from a depth <= 6 decision tree (min leaf 3) on generic features
             (token presence; numbers named after the preceding word), fitted to verified records, plus R2 top 4
  selfnotes  R4: every 20 experiences the frozen model rewrites a <= 300-token notes file from recent outcomes, plus
             R2 top 4

Baselines may be strong in any way (DEMO_DESIGN §5); this file is not audited for domain vocabulary, but nothing in it
is PolicyDesk-specific: it sees only the public setup text and the §3.4 records.

  python demo/memory_arms.py --arm hybrid --model SmolLM2-360M [--k 4]      (spawned by policydesk.env)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_TOK = re.compile(r"\w+|[^\w\s]")
_NUM = re.compile(r"(?<![\w-])\$?(\d[\d,]*(?:\.\d+)?)")


def compact(rec: dict) -> str:
    tried = "; ".join(f"{a['action']} -> {a['verdict']}" for a in rec["attempts"])
    return f"Case: {rec['prompt']}\nTried: {tried}" + ("" if rec["solved"] else " (unsolved)")


def verified(rec: dict):
    return next((a["action"] for a in rec["attempts"] if a["verdict"] == "correct"), None)


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = [Counter(_TOK.findall(d.lower())) for d in docs]
        self.len = [sum(d.values()) for d in self.docs]
        self.avg = (sum(self.len) / len(self.len)) if self.len else 1.0
        df = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.k1, self.b = k1, b

    def scores(self, q: str) -> np.ndarray:
        qt = Counter(_TOK.findall(q.lower()))
        out = np.zeros(len(self.docs))
        for i, d in enumerate(self.docs):
            s = 0.0
            for t in qt:
                tf = d.get(t, 0)
                if tf:
                    s += self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.len[i] /
                                                                                 self.avg))
            out[i] = s
        return out


def features(text: str, positional: bool = False) -> dict:
    """Generic features: presence of each lower-cased token; each number named after the preceding word (J's R3).
    positional=True adds each number's (line, rank-in-line) slot, which does not depend on template wording."""
    f = {f"tok={t}": 1.0 for t in set(_TOK.findall(text.lower())) if not t.isdigit()}
    words = list(re.finditer(r"[A-Za-z_]+", text))
    for m in _NUM.finditer(text):
        prev = [w.group(0).lower() for w in words if w.end() <= m.start()]
        name = prev[-1] if prev else "start"
        try:
            f[f"num_after={name}"] = float(m.group(1).replace(",", ""))
        except ValueError:
            pass
    if positional:
        for j, line in enumerate(text.split("\n")):
            for k, m in enumerate(_NUM.finditer(line)):
                try:
                    f[f"num_slot={j}.{k}"] = float(m.group(1).replace(",", ""))
                except ValueError:
                    pass
    return f


class Memory:
    def __init__(self, arm: str, k: int, reader=None):
        self.arm, self.k, self.reader = arm, k, reader
        self.recs: list = []
        self.notes = ""
        self.rules = ""
        self._emb = None
        self._ml = None

    # ------------------------------------------------------------------ retrieval
    def minilm(self):
        if self._ml is None:
            import glob

            import torch
            from transformers import AutoModel, AutoTokenizer
            p = glob.glob("/workspace/.hf_home/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/*/")[0]
            tok, m = AutoTokenizer.from_pretrained(p), AutoModel.from_pretrained(p)
            m.eval()

            def emb(texts):
                with torch.no_grad():
                    b = tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
                    h = m(**b).last_hidden_state
                    mk = b["attention_mask"].unsqueeze(-1).float()
                    return torch.nn.functional.normalize((h * mk).sum(1) / mk.sum(1), dim=-1).numpy()
            self._ml = emb
        return self._ml

    def embeddings(self):
        if self._emb is None or len(self._emb) != len(self.recs):
            new = self.recs[0 if self._emb is None else len(self._emb):]
            e = self.minilm()([r["prompt"] for r in new]) if new else np.zeros((0, 384))
            self._emb = e if self._emb is None else np.vstack([self._emb, e])
        return self._emb

    def retrieve(self, q: str, k: int, how: str) -> list:
        if not self.recs:
            return []
        bm = BM25([compact(r) for r in self.recs]).scores(q)
        r_bm = np.argsort(-bm, kind="stable")
        if how == "bm25":
            return [int(i) for i in r_bm[:k]]
        cos = self.embeddings() @ self.minilm()([q])[0]
        r_ml = np.argsort(-cos, kind="stable")
        rrf = np.zeros(len(self.recs))
        for rank, i in enumerate(r_bm):
            rrf[i] += 1 / (60 + rank + 1)
        for rank, i in enumerate(r_ml):
            rrf[i] += 1 / (60 + rank + 1)
        return [int(i) for i in np.argsort(-rrf, kind="stable")[:k]]

    # ------------------------------------------------------------------ R3 rule induction
    def induce_rules(self, max_lines: int = 12) -> str:
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.tree import DecisionTreeClassifier
        solved = [r for r in self.recs if r["solved"]]
        if len(solved) < 6:
            return ""
        X = [features(r["prompt"]) for r in solved]
        y = [verified(r) for r in solved]
        dv = DictVectorizer(sparse=False)
        A = dv.fit_transform(X)
        t = DecisionTreeClassifier(max_depth=6, min_samples_leaf=3, random_state=0).fit(A, y)
        names, tr = dv.get_feature_names_out(), t.tree_
        leaves = []

        def walk(node, conds):
            if tr.children_left[node] == -1:
                cls = t.classes_[int(np.argmax(tr.value[node][0]))]
                leaves.append((int(tr.n_node_samples[node]), conds, cls))
                return
            f, th = names[tr.feature[node]], tr.threshold[node]
            if f.startswith("tok="):
                walk(tr.children_left[node], conds + [f"text lacks '{f[4:]}'"])
                walk(tr.children_right[node], conds + [f"text has '{f[4:]}'"])
            else:
                walk(tr.children_left[node], conds + [f"number after '{f[10:]}' <= {th:g}"])
                walk(tr.children_right[node], conds + [f"number after '{f[10:]}' > {th:g}"])
        walk(0, [])
        leaves.sort(key=lambda x: -x[0])
        lines = [f"IF {' AND '.join(c) if c else 'always'} THEN {cls}" for _, c, cls in leaves[:max_lines]]
        return "\n".join(lines)

    # ------------------------------------------------------------------ R4 self-notes
    def rewrite_notes(self) -> None:
        recent = "\n".join(compact(r) for r in self.recs[-20:])
        prompt = (f"Current notes:\n{self.notes or '(none)'}\n\nRecent cases with verdicts:\n{recent}\n\nRewrite the "
                  "notes (at most 300 tokens) as short rules that explain which action is correct for which kind of "
                  "case. Notes:")
        self.notes = self.reader.generate(prompt, 300)

    # ------------------------------------------------------------------ context for one query
    def context(self, q: str) -> str:
        parts = []
        if self.arm in ("bm25", "hybrid"):
            ids = self.retrieve(q, self.k, self.arm)
        elif self.arm in ("rulenotes", "selfnotes"):
            ids = self.retrieve(q, 4, "hybrid")
        else:
            ids = []
        if self.arm == "rulenotes" and self.rules:
            parts.append("Rules induced from past verified cases:\n" + self.rules)
        if self.arm == "selfnotes" and self.notes:
            parts.append("Notes:\n" + self.notes)
        if ids:
            parts.append("Similar past cases with verdicts:\n" + "\n\n".join(compact(self.recs[i]) for i in ids))
        return "\n\n".join(parts)

    def cache_hit(self, q: str):
        norm = re.sub(r"\s+", " ", q.strip().lower())
        for r in self.recs:
            if verified(r) and re.sub(r"\s+", " ", r["prompt"].strip().lower()) == norm:
                return verified(r)
        return None

    def knn(self, q: str, k: int = 7):
        sol = [i for i, r in enumerate(self.recs) if r["solved"]]
        if not sol:
            return None
        cos = self.embeddings()[sol] @ self.minilm()([q])[0]
        top = [sol[i] for i in np.argsort(-cos, kind="stable")[:k]]
        votes = Counter(verified(self.recs[i]) for i in top)
        best = max(votes.values())
        return next(verified(self.recs[i]) for i in top if votes[verified(self.recs[i])] == best)

    def end_block(self, pos: int) -> None:
        if self.arm == "rulenotes":
            self.rules = self.induce_rules()
        if self.arm == "selfnotes" and pos % 20 == 0 and self.reader is not None:
            self.rewrite_notes()

    def save(self, d: str) -> dict:
        os.makedirs(d, exist_ok=True)
        files = {"records.jsonl": "\n".join(json.dumps(r) for r in self.recs), "notes.txt": self.notes,
                 "rules.txt": self.rules}
        out = {}
        for n, txt in files.items():
            open(os.path.join(d, n), "w").write(txt)
            out[n] = hashlib.sha256(txt.encode()).hexdigest()
        return {"weights": {}, "memory": out}

    def load(self, d: str) -> None:
        self.recs = [json.loads(x) for x in open(os.path.join(d, "records.jsonl")) if x.strip()]
        self.notes = open(os.path.join(d, "notes.txt")).read()
        self.rules = open(os.path.join(d, "rules.txt")).read()
        self._emb = None


class FrozenReader:
    """The shared decoder with a memory block prepended to the user message."""

    def __init__(self, model: str, system: str):
        from demo.decoder import Reader
        self.r = Reader(model)
        self.r.set_system(system)

    def answer(self, view: dict, ctx: str) -> dict:
        v = dict(view)
        if ctx:
            v["prompt"] = f"{ctx}\n\nNew case:\n{view['prompt']}"
        return self.r.answer(v)

    def generate(self, prompt: str, max_new: int) -> str:
        import torch
        tok, m = self.r.tok, self.r.m
        msgs = [{"role": "user", "content": prompt}]
        kw = {"enable_thinking": False} if self.r.qwen else {}
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", **kw)
        with torch.no_grad():
            out = m.generate(ids, max_new_tokens=max_new, do_sample=False)
        return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["cache", "knn", "bm25", "hybrid", "rulenotes", "selfnotes"])
    ap.add_argument("--model", default="SmolLM2-360M")
    ap.add_argument("--k", type=int, default=4)
    a = ap.parse_args()
    mem = Memory(a.arm, a.k)
    reader = None
    for line in sys.stdin:
        m = json.loads(line)
        t = m["type"]
        out: dict = {"ok": True}
        if t == "setup":
            if a.arm != "knn":
                pub = m["public"]
                reader = FrozenReader(a.model, pub["manual"] + "\n\n" + pub["action_grammar"])
                mem.reader = reader
        elif t == "act":
            v = m["view"]
            tried = {h["action"] for h in v["history"]}
            first = None
            if a.arm == "cache":
                first = mem.cache_hit(v["prompt"])
            elif a.arm == "knn":
                first = mem.knn(v["prompt"])
            if first and first not in tried:
                out = {"action": first}
            elif reader is not None:
                res = reader.answer({"prompt": v["prompt"], "answer_type": "action",
                                     "valid_actions": v["valid_actions"]}, mem.context(v["prompt"]))
                means = [float.fromhex(x) for x in res["mean"]]
                order = sorted(range(len(means)), key=lambda i: (-means[i], i))
                out = {"action": next(v["valid_actions"][i] for i in order if v["valid_actions"][i] not in tried)}
            else:
                out = {"action": next(x for x in v["valid_actions"] if x not in tried)}
        elif t == "observe":
            mem.recs.append(m["record"])
        elif t == "end_block":
            mem.end_block(len(mem.recs))
        elif t == "save":
            out = mem.save(m["path"])
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()
        if t == "quit":
            break


if __name__ == "__main__":
    main()

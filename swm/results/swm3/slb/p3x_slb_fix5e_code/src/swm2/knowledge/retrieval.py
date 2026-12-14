"""Lexical retrieval (BM25F-lite) with an optional embedding hook. Stdlib only, deterministic, no paid calls.

The index is incremental (add/remove one document) so a commit touching a few entries does not rebuild it.
Field weights: the brief is the retrieval path (hermit ``author-knowledge``: "the FIRST LINE is the retrieval
path"), so it weighs double.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Callable, Iterable, Sequence

_TOK = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an the and or of to in on for by with at from as is are was were be been being it its this that these those "
    "there here do does did not no if then than so such can could should would may might must will shall into "
    "out up down over under about after before when where which who whom what how why all any each every some "
    "only also just very more most other our your their his her we you they i me my us them he she".split()
)

FIELD_WEIGHTS = {"brief": 2.0, "body": 1.0, "when": 1.0, "tags": 1.5, "scope": 0.5, "id": 0.5}


def stem(tok: str) -> str:
    """A light, deterministic suffix stripper (plural / -ing / -ed); enough for paraphrase overlap."""
    if len(tok) <= 3 or tok.isdigit():
        return tok
    for suf, rep, min_len in (("ies", "y", 5), ("sses", "ss", 6), ("ing", "", 6), ("ed", "", 5),
                              ("es", "", 5), ("s", "", 4)):
        if tok.endswith(suf) and len(tok) >= min_len:
            if suf == "s" and tok.endswith(("ss", "us", "is")):
                return tok
            if suf == "es" and not tok.endswith(("ches", "shes", "xes", "zes", "sses")):
                continue
            return tok[: len(tok) - len(suf)] + rep
    return tok


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in _TOK.findall(str(text).lower()) if t not in STOPWORDS]


class BM25Index:
    """Incremental BM25 over weighted fields."""

    def __init__(self, k1: float = 1.2, b: float = 0.75, field_weights: dict[str, float] | None = None):
        self.k1, self.b = k1, b
        self.weights = dict(FIELD_WEIGHTS if field_weights is None else field_weights)
        self.postings: dict[str, dict[str, float]] = {}
        self.doc_terms: dict[str, dict[str, float]] = {}
        self.doc_len: dict[str, float] = {}
        self.total_len = 0.0

    def __len__(self) -> int:
        return len(self.doc_terms)

    def __contains__(self, doc_id: str) -> bool:
        return doc_id in self.doc_terms

    def add(self, doc_id: str, fields: dict[str, str]) -> None:
        if doc_id in self.doc_terms:
            self.remove(doc_id)
        tf: dict[str, float] = {}
        for name, text in fields.items():
            w = self.weights.get(name, 1.0)
            for t, c in Counter(tokenize(text)).items():
                tf[t] = tf.get(t, 0.0) + w * c
        self.doc_terms[doc_id] = tf
        dl = sum(tf.values())
        self.doc_len[doc_id] = dl
        self.total_len += dl
        for t, v in tf.items():
            self.postings.setdefault(t, {})[doc_id] = v

    def remove(self, doc_id: str) -> None:
        tf = self.doc_terms.pop(doc_id, None)
        if tf is None:
            return
        self.total_len -= self.doc_len.pop(doc_id, 0.0)
        for t in tf:
            p = self.postings.get(t)
            if p is not None:
                p.pop(doc_id, None)
                if not p:
                    del self.postings[t]

    def stats_over(self, members: Iterable[str]) -> "CorpusStats":
        """Corpus statistics (document count, average length, lazily document frequencies) over ``members``
        only: the documents a scoped query is allowed to see. Ids not in the index are ignored."""
        ids = frozenset(d for d in members if d in self.doc_terms)
        return CorpusStats(ids, sum(self.doc_len[d] for d in ids))

    def scores(self, query_tokens: Sequence[str], allowed: set[str] | frozenset[str] | None = None,
               stats: "CorpusStats | None" = None) -> dict[str, float]:
        """BM25 scores of the documents in ``allowed`` (all if None). ``stats``: compute IDF, the document count
        and the average document length over that sub-corpus (``stats_over``) instead of the whole index, so
        documents outside it cannot change the ranking inside it."""
        n = len(self.doc_terms) if stats is None else stats.n
        if n == 0:
            return {}
        total = self.total_len if stats is None else stats.total_len
        avgdl = total / n if total > 0 else 1.0
        out: dict[str, float] = {}
        for t in dict.fromkeys(query_tokens):  # unique, order kept
            post = self.postings.get(t)
            if not post:
                continue
            df = len(post) if stats is None else stats.df(t, post)
            if df == 0:  # the term occurs only outside the sub-corpus: nothing in it can match
                continue
            idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            k1, b = self.k1, self.b
            for d, tf in post.items():
                if allowed is not None and d not in allowed:
                    continue
                dl = self.doc_len[d]
                out[d] = out.get(d, 0.0) + idf * tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * dl / avgdl))
        return out


class CorpusStats:
    """BM25 statistics of a sub-corpus (e.g. the entries eligible at one scope). Document frequencies are
    counted on first use and cached; the object is immutable otherwise, so a holder invalidates it by dropping
    it when the index changes."""

    __slots__ = ("members", "n", "total_len", "_df")

    def __init__(self, members: frozenset[str], total_len: float):
        self.members = members
        self.n = len(members)
        self.total_len = float(total_len)
        self._df: dict[str, int] = {}

    def df(self, term: str, postings: dict[str, float]) -> int:
        v = self._df.get(term)
        if v is None:
            m = self.members
            if len(postings) <= len(m):
                v = sum(1 for d in postings if d in m)
            else:
                v = sum(1 for d in m if d in postings)
            self._df[term] = v
        return v


# --------------------------------------------------------------------------------------------- embeddings
Embedder = Callable[[list[str]], list[list[float]]]


class VectorCache:
    """Caches entry vectors by content hash so an optional embedder is called once per distinct text."""

    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self._cache: dict[str, list[float]] = {}

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def vectors(self, texts: list[str]) -> list[list[float]]:
        keys = [self._key(t) for t in texts]
        missing = [(k, t) for k, t in zip(keys, texts) if k not in self._cache]
        if missing:
            uniq = list(dict.fromkeys(missing))
            vecs = self.embedder([t for _, t in uniq])
            for (k, _), v in zip(uniq, vecs):
                self._cache[k] = _unit(v)
        return [self._cache[k] for k in keys]


def _unit(v: Iterable[float]) -> list[float]:
    v = [float(x) for x in v]
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class HashingEmbedder:
    """A deterministic, dependency-free stand-in for an embedding model: character trigrams hashed into ``dim``
    buckets. It has no semantics; it exists to exercise the embedding hook in tests and benchmarks."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def __call__(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            v = [0.0] * self.dim
            for tok in tokenize(text):
                s = f"#{tok}#"
                for i in range(len(s) - 2):
                    h = int.from_bytes(hashlib.blake2b(s[i:i + 3].encode(), digest_size=4).digest(), "big")
                    v[h % self.dim] += 1.0
            out.append(v)
        return out

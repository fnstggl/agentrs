#!/usr/bin/env python3
"""Deduplicate kb/papers_*.jsonl (+ proposal/ICL reference tables) and kb/repos_*.jsonl.

Outputs: kb/papers_dedup.jsonl, kb/repos_dedup.jsonl, kb/tools/dedup_report.json (stats for the README).
Input kb/papers_*.jsonl / repos_*.jsonl are only read. Re-runnable and deterministic.
"""
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import litlib as L

KB = L.KB
FILE_ORDER = ["A", "B", "C", "D", "E", "X2", "icl", "SYNTH"]  # SYNTH added by coordinator (session 2, LIT-SYNTH records)
SCHEMA = ["id", "title", "authors", "year", "venue", "status", "source_url", "arxiv_id", "doi", "verified",
          "problem", "mechanism", "guarantees", "params_updated", "task_identity", "stores_history",
          "param_growth", "evidence", "failure_modes", "relevance_to_cam", "code", "tags", "notes_by"]
CONFLICT_FIELDS = ["venue", "year", "authors", "status", "verified", "doi", "arxiv_id"]


def atomic_write(path, text):
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def present(v):
    return v is not None and v != "" and v != []


# ----------------------------------------------------------------------------- loading
def load_papers():
    recs = []
    for t in FILE_ORDER:
        p = KB / f"papers_{t}.jsonl"
        for i, ln in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if ln.strip():
                d = json.loads(ln)
                d["_src"] = f"papers_{t}"
                d["_kind"] = "kb"
                d["_ord"] = len(recs)
                recs.append(d)
    return recs


def stub_to_rec(s, ord_):
    d = {k: None for k in SCHEMA}
    d.update({"id": None, "title": s["title"], "authors": s["authors"], "year": s["year"], "venue": s["venue"],
              "doi": s["doi"], "arxiv_id": s["arxiv_id"], "verified": s["verified"]})
    d["_src"] = s["source"]
    d["_kind"] = "ref"
    d["_ord"] = ord_
    d["_refkey"] = s.get("ref_key")
    d["_note"] = s["verification_note"]
    d["_raw"] = s["raw"]
    return d


# ----------------------------------------------------------------------------- clustering
class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def f(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def u(self, a, b):
        a, b = self.f(a), self.f(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def keys_of(d):
    ks = {}
    ks["doi"] = L.norm_doi(d.get("doi"))
    ks["arxiv"] = L.norm_arxiv(d.get("arxiv_id"))
    su = L.norm_url(d.get("source_url"))
    ks["url"] = su
    # a DOI / arXiv URL also yields the id keys
    if su and su.startswith("arxiv:") and not ks["arxiv"]:
        ks["arxiv"] = L.norm_arxiv(su[6:])
    if su and su.startswith("doi:") and not ks["doi"]:
        ks["doi"] = L.norm_doi(su[4:])
    t = L.norm_title(d.get("title"))
    ks["title"] = t if len(t) >= 12 else None
    return ks


def cluster(recs):
    n = len(recs)
    uf = UF(n)
    ks = [keys_of(r) for r in recs]
    refused = []
    members = {i: {i} for i in range(n)}

    def ids_of(root):
        dois, arx = set(), set()
        for m in members[root]:
            if ks[m]["doi"]:
                dois.add(ks[m]["doi"])
            if ks[m]["arxiv"]:
                arx.add(ks[m]["arxiv"])
        return dois, arx

    for kind in ["doi", "arxiv", "url", "title"]:
        idx = defaultdict(list)
        for i in range(n):
            if ks[i][kind]:
                idx[ks[i][kind]].append(i)
        for val, ids in sorted(idx.items(), key=lambda kv: kv[1]):
            for j in ids[1:]:
                a, b = uf.f(ids[0]), uf.f(j)
                if a == b:
                    continue
                da, aa = ids_of(a)
                db, ab = ids_of(b)
                if len(da | db) > 1 or len(aa | ab) > 1:
                    refused.append({"by": kind, "key": val,
                                    "a": recs[ids[0]].get("id") or recs[ids[0]]["title"],
                                    "b": recs[j].get("id") or recs[j]["title"],
                                    "reason": f"conflicting identifiers dois={sorted(da | db)} arxiv={sorted(aa | ab)}"})
                    continue
                uf.u(a, b)
                r = uf.f(a)
                members[r] = members[a] | members[b]
    groups = defaultdict(list)
    for i in range(n):
        groups[uf.f(i)].append(i)
    return list(groups.values()), ks, refused


# ----------------------------------------------------------------------------- merging
def src_label(r):
    return r["_src"]


def merge_group(idxs, recs, ks):
    rs = [recs[i] for i in idxs]
    # primary: kb records first (file order), verified first
    rs_sorted = sorted(rs, key=lambda r: (r["_kind"] != "kb", r["verified"] is not True, r["_ord"]))
    prim = rs_sorted[0]
    out = {}
    alternates = defaultdict(list)
    conflicts = []
    for f in SCHEMA:
        if f in ("tags",):
            continue
        vals = [(src_label(r), r[f]) for r in rs_sorted if present(r.get(f))]
        if f == "verified":
            vals = [(src_label(r), r["verified"]) for r in rs_sorted if r.get("verified") is not None]
        if not vals:
            out[f] = None
            continue
        out[f] = vals[0][1]
        if f == "code":
            strs = []
            for _, v in vals:
                for x in ([v] if isinstance(v, str) else v):
                    if x not in strs:
                        strs.append(x)
            out[f] = strs[0] if len(strs) == 1 else strs
            continue
        # distinct values
        distinct = []
        for s, v in vals:
            if not any(v == dv for _, dv in distinct):
                distinct.append((s, v))
        if len(distinct) == 1:
            continue
        # conflict detection per field
        if f == "venue":
            real = []
            for s, v in distinct:
                bad = [(rs_, rv) for rs_, rv in real if not L.venues_compatible(v, rv)]
                if not bad:
                    real.append((s, v))
                else:
                    conflicts.append({"field": f, "a": {"source": bad[0][0], "value": bad[0][1]},
                                      "b": {"source": s, "value": v}})
            # keep longest compatible value as the refinement
            out[f] = max((v for _, v in real), key=len) if real else vals[0][1]
        elif f == "authors":
            for s, v in distinct[1:]:
                if not L.authors_compatible(distinct[0][1], v):
                    conflicts.append({"field": f, "a": {"source": distinct[0][0], "value": distinct[0][1]},
                                      "b": {"source": s, "value": v}})
            out[f] = max((v for _, v in distinct), key=len)
        elif f in ("year", "status", "verified", "doi", "arxiv_id"):
            norm = {"doi": L.norm_doi, "arxiv_id": L.norm_arxiv}.get(f, lambda x: x)
            seen = {}
            for s, v in distinct:
                seen.setdefault(norm(v), (s, v))
            if len(seen) > 1:
                (sa, va), (sb, vb) = list(seen.values())[:2]
                conflicts.append({"field": f, "a": {"source": sa, "value": va}, "b": {"source": sb, "value": vb}})
                if f == "verified":
                    out[f] = False
        else:
            if f not in ("id", "title", "source_url", "notes_by"):
                alternates[f] = [{"source": s, "value": v} for s, v in distinct[1:]]
            elif f in ("source_url", "notes_by"):
                alternates[f] = [{"source": s, "value": v} for s, v in distinct[1:]]
    if out.get("verified") is None:
        out["verified"] = None
    # tags union
    tags = []
    for r in rs_sorted:
        for t in r.get("tags") or []:
            if t not in tags:
                tags.append(t)
    out["tags"] = tags
    # ids
    kb_ids = [r["id"] for r in rs_sorted if r["_kind"] == "kb"]
    stub_keys = [r["_refkey"] for r in rs_sorted if r["_kind"] == "ref" and r.get("_refkey")]
    if kb_ids:
        out["id"] = kb_ids[0]
    elif stub_keys and not re.match(r"^(S2|OA)-", stub_keys[0]):
        out["id"] = stub_keys[0]
    else:
        au = (L.surnames(out["authors"], 1) or ["anon"])[0]
        w = re.findall(r"[a-z]+", L.strip_accents(out["title"] or "").lower())
        w = [x for x in w if x not in {"a", "an", "the", "on", "of", "for", "and", "in", "to"}]
        out["id"] = f"{au}{out['year'] or ''}{w[0] if w else 'ref'}"
    out["aliases"] = sorted({x for x in kb_ids + stub_keys if x != out["id"]})
    out["sources"] = sorted({src_label(r) for r in rs_sorted})
    out["n_merged_records"] = len(rs_sorted)
    out["verification_notes"] = [{"source": src_label(r), "note": r["_note"]} for r in rs_sorted if r.get("_note")]
    if alternates:
        out["alternates"] = dict(alternates)
    out["conflicts"] = conflicts
    # if any contributing explicit verified=False and any True, verified already forced False via conflict
    return out


def attach_weak(papers, x1_refs):
    """X1 author-year bullets: attach as a source note only when exactly one record matches surname+year."""
    unresolved = []
    for ref in x1_refs:
        hits = [p for p in papers if p["year"] == ref["year"] and L.surnames(p["authors"], 1) == [ref["first_surname"]]]
        if len(hits) == 1:
            hits[0]["sources"] = sorted(set(hits[0]["sources"]) | {ref["source"] + " [author-year match only]"})
        else:
            unresolved.append({"ref": ref["raw"], "candidates": [h["id"] for h in hits]})
    return unresolved


def dedup_papers():
    kb = load_papers()
    stubs = [stub_to_rec(s, len(kb) + i) for i, s in enumerate(L.all_ref_stubs())]
    recs = kb + stubs
    groups, ks, refused = cluster(recs)
    groups.sort(key=lambda g: min(g))
    merged = [merge_group(g, recs, ks) for g in groups]
    # unique ids
    seen = {}
    for m in merged:
        base = m["id"]
        if base in seen:
            seen[base] += 1
            m["aliases"].append(f"(id collision with another record; was {base})")
            m["id"] = f"{base}_{seen[base]}"
        else:
            seen[base] = 1
    unresolved = attach_weak(merged, L.parse_x1_refs())
    return kb, stubs, merged, refused, unresolved, groups, recs


# ----------------------------------------------------------------------------- repositories
def norm_repo(u):
    if not u:
        return None
    u = u.strip().lower()
    u = re.sub(r"^https?://(www\.)?", "", u)
    u = re.sub(r"[?#].*$", "", u)
    u = re.sub(r"/(tree|blob)/.*$", "", u)
    u = re.sub(r"\.git$", "", u).rstrip("/")
    return u


def dedup_repos():
    recs = []
    for t in ["A", "B", "C", "D", "E", "SYNTH"]:
        for ln in (KB / f"repos_{t}.jsonl").read_text(encoding="utf-8").splitlines():
            if ln.strip():
                d = json.loads(ln)
                d["_src"] = f"repos_{t}"
                recs.append(d)
    groups = defaultdict(list)
    for r in recs:
        groups[norm_repo(r["url"])].append(r)
    out = []
    for key, rs in groups.items():
        m = {"url": rs[0]["url"], "url_normalised": key}
        shas = []
        for r in rs:
            sha = r.get("commit_sha")
            if sha and sha not in [s["sha"] for s in shas]:
                shas.append({"sha": sha, "source": r["_src"], "date_checked": r.get("date_checked")})
            elif sha:
                [s for s in shas if s["sha"] == sha][0]["source"] += "+" + r["_src"]
        m["commit_shas"] = shas
        fields = sorted({k for r in rs for k in r} - {"url", "commit_sha", "_src"})
        conflicts = []
        alts = {}
        for f in fields:
            vals = [(r["_src"], r[f]) for r in rs if present(r.get(f)) or r.get(f) is False]
            if not vals:
                m[f] = None
                continue
            m[f] = vals[0][1]
            dist = []
            for s, v in vals:
                if not any(v == dv for _, dv in dist):
                    dist.append((s, v))
            if len(dist) > 1:
                if f in ("license", "language", "reproduced"):
                    conflicts.append({"field": f, "a": {"source": dist[0][0], "value": dist[0][1]},
                                      "b": {"source": dist[1][0], "value": dist[1][1]}})
                else:
                    alts[f] = [{"source": s, "value": v} for s, v in dist[1:]]
        m["sources"] = sorted({r["_src"] for r in rs})
        m["n_merged_records"] = len(rs)
        m["conflicts"] = conflicts
        if alts:
            m["alternates"] = alts
        out.append(m)
    return recs, out


def main():
    kb, stubs, merged, refused, unresolved, groups, recs = dedup_papers()
    atomic_write(KB / "papers_dedup.jsonl", "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in merged))
    repo_in, repo_out = dedup_repos()
    atomic_write(KB / "repos_dedup.jsonl", "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in repo_out))
    per_file = {}
    for t in FILE_ORDER:
        per_file[f"papers_{t}"] = sum(1 for r in kb if r["_src"] == f"papers_{t}")
    stub_by_src = defaultdict(int)
    for s in stubs:
        stub_by_src[s["_src"]] += 1
    multi = [m for m in merged if m["n_merged_records"] > 1]
    rep = {"papers_in_kb": len(kb), "per_kb_file": per_file, "ref_stubs_in": len(stubs),
           "ref_stubs_by_source": dict(stub_by_src), "papers_out": len(merged),
           "groups_with_merges": len(multi),
           "ref_only_records_out": sum(1 for m in merged if all(s not in per_file for s in m["sources"] if "[" not in s)),
           "refused_merges": refused, "x1_author_year_unresolved": unresolved,
           "repos_in": len(repo_in), "repos_out": len(repo_out),
           "repos_in_by_file": {f"repos_{t}": sum(1 for r in repo_in if r["_src"] == f"repos_{t}") for t in ["A", "B", "C", "D", "E", "SYNTH"]}}
    atomic_write(KB / "tools" / "dedup_report.json", json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("refused_merges", "x1_author_year_unresolved")}, indent=1))
    print("refused", len(refused), "x1 unresolved", len(unresolved))


if __name__ == "__main__":
    main()

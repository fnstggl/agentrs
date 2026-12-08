#!/usr/bin/env python3
"""Build kb/lit_matrix.csv and kb/LIT_MATRIX_README.md from kb/papers_dedup.jsonl, kb/repos_dedup.jsonl and
kb/tools/dedup_report.json (run dedup.py first). Deterministic, standard library only."""
import csv
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import litlib as L

KB = L.KB
NR = "not recorded"
COLS = ["citation", "venue_year", "verified_source", "architecture", "learning_objective",
        "memory_access_assumptions", "task_identity_assumptions", "parameter_growth",
        "persistent_storage_growth", "guarantee_type", "generalization_evidence", "plasticity_evidence",
        "experiment_scale", "code_availability", "known_limitations", "relevance_to_cam"]

# --- keyword rules (mechanical sentence selection, verbatim text only) ---------------------------------------
KW_STORAGE = re.compile(r"grow|per task|per sample|per-task|per-sample|linear in|O\(|bounded|constant|unbounded|"
                        r"sublinear|bytes|MB|GB|stores? (all|every)|buffer|memory size|\bn x\b|rank", re.I)
KW_GENERAL = re.compile(r"generali[sz]|held-out|held out|unseen|out-of-distribution|\bOOD\b|forward transfer|"
                        r"zero-shot|transfer|test (accuracy|set|error)|new tasks?|novel", re.I)
KW_PLAST = re.compile(r"plasticity|forward transfer|learn(s|ing)? new|new tasks?|adapt|intransigence|"
                      r"just-learned|learning accuracy|ability to learn|stability-plasticity", re.I)
KW_SCALE = re.compile(r"\d|MNIST|CIFAR|ImageNet|tasks?\b|seeds?|parameters|layers|billion|million|\bB\b|\bM\b|"
                      r"benchmark|dataset|samples|GPU|scale", re.I)
THEORY_ONLY = re.compile(r"^\s*(theory only|theoretical|no (numerical )?experiments?|none\b|no empirical)", re.I)


def sentences(text):
    text = re.sub(r"\s+", " ", str(text)).strip()
    parts = re.split(r"(?<=[.;])\s+(?=[A-Z\[(\"'0-9])", text)
    return [p for p in parts if p]


def pick(text, rx):
    if not text:
        return []
    return [s for s in sentences(text) if rx.search(s)]


def s_(v):
    """verbatim string of a field value, or None if absent."""
    if v is None or v == "" or v == []:
        return None
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, list):
        return "; ".join(str(x) for x in v)
    return re.sub(r"\s+", " ", str(v)).strip()


def citation(p):
    au = p.get("authors")
    if au:
        if len(au) > 3 and "et al" not in " ".join(au[3:]).lower():
            au = au[:3] + ["et al."]
        a = ", ".join(au)
    else:
        a = None
    parts = [x for x in [a, f"({p['year']})" if p.get("year") else None, p.get("title")] if x]
    return " ".join(parts) if parts else NR


def venue_year(p):
    v, y, st = p.get("venue"), p.get("year"), p.get("status")
    if not (v or y):
        return NR
    out = v or ""
    if y and not (v and str(y) in v):
        out = f"{out} {y}".strip()
    if st:
        out += f" [{st}]"
    return out


def verified_source(p):
    url = p.get("source_url")
    ids = [x for x in [f"doi:{p['doi']}" if p.get("doi") else None,
                       f"arXiv:{p['arxiv_id']}" if p.get("arxiv_id") else None] if x]
    ref = " ".join(ids + ([url] if url else []))
    if not ref and p.get("verification_notes"):
        ref = "; ".join(f"{n['source']}: {n['note']}" for n in p["verification_notes"][:2])
    v = p.get("verified")
    tag = {True: "verified", False: "NOT verified"}.get(v, "verification not recorded")
    return f"{tag}: {ref}" if ref else tag


def code_avail(p, repos):
    c = p.get("code")
    urls = [] if not c else ([c] if isinstance(c, str) else list(c))
    if not urls:
        return NR
    out = []
    for u in urls:
        key = None
        mm = re.search(r"https?://\S+", u)
        if mm:
            key = re.sub(r"[).,;]+$", "", mm.group(0))
        r = repos.get(L_repo(key)) if key else None
        if r:
            shas = ",".join(s["sha"][:10] for s in r["commit_shas"])
            u = f"{u} [repo record: commit {shas}; reproduced={r.get('reproduced')}]"
        out.append(u)
    return "; ".join(out)


def L_repo(u):
    import dedup
    return dedup.norm_repo(u)


def row(p, repos):
    r = {}
    r["citation"] = citation(p)
    r["venue_year"] = venue_year(p)
    r["verified_source"] = verified_source(p)
    r["architecture"] = s_(p.get("mechanism")) or NR
    r["learning_objective"] = s_(p.get("problem")) or NR
    r["memory_access_assumptions"] = s_(p.get("stores_history")) or NR
    r["task_identity_assumptions"] = s_(p.get("task_identity")) or NR
    r["parameter_growth"] = s_(p.get("param_growth")) or NR
    st = pick(p.get("stores_history"), KW_STORAGE) + pick(p.get("param_growth"), KW_STORAGE)
    seen, st2 = set(), []
    for x in st:
        if x not in seen:
            seen.add(x)
            st2.append(x)
    r["persistent_storage_growth"] = " ".join(st2) if st2 else NR
    r["guarantee_type"] = s_(p.get("guarantees")) or NR
    ev = s_(p.get("evidence"))
    if ev and THEORY_ONLY.match(ev):
        r["generalization_evidence"] = NR
        r["plasticity_evidence"] = NR
        r["experiment_scale"] = ev
    else:
        g = pick(ev, KW_GENERAL)
        pl = pick(ev, KW_PLAST)
        sc = pick(ev, KW_SCALE)
        r["generalization_evidence"] = " ".join(g) if g else NR
        r["plasticity_evidence"] = " ".join(pl) if pl else NR
        r["experiment_scale"] = " ".join(sc[:2]) if sc else NR
    r["code_availability"] = code_avail(p, repos)
    r["known_limitations"] = s_(p.get("failure_modes")) or NR
    r["relevance_to_cam"] = s_(p.get("relevance_to_cam")) or NR
    return r


# --- the 23 topics ------------------------------------------------------------------------------------------
TOPICS = [
    ("1 Ideal Continual Learner", r"ideal continual learner|\bicl\b", None),
    ("2 Optimal CL has perfect memory / NP-hard", r"perfect memory|np-hard|optimal continual learning", None),
    ("3 ACIL and related analytic methods", r"\bacil\b|analytic|recursive least|closed-form|least[- ]squares|\bridge\b|\brls\b", None),
    ("4 RanPAC", r"ranpac|random projection", None),
    ("5 Adam-NSCL", r"adam-nscl|nscl|null[- ]space", None),
    ("6 OGD, GPM, OWM, functional regularization",
     r"orthogonal gradient|gradient projection|orthogonal weight|\bowm\b|\bogd\b|\bgpm\b|functional regulari[sz]|function-space|functional reg", None),
    ("7 AlphaEdit / sequential knowledge editing",
     r"alphaedit|model editing|knowledge editing|\bmemit\b|\brome\b|locating and editing|sequential edit|editing", None),
    ("8 Meta Memory Layers at Scale", r"memory layers", None),
    ("9 Product Key Memory", r"product[- ]key|\bpkm\b", None),
    ("10 Sparse memory fine-tuning", r"sparse memory", None),
    ("11 Controlled superposition", r"superposition", None),
    ("12 Hyperdimensional representations",
     r"hyperdimensional|vector[- ]symbolic|\bhdc\b|\bvsa\b|holographic|tensor product|binding", None),
    ("13 Sparse distributed memory", r"sparse distributed memory|\bsdm\b|kanerva|cmac", None),
    ("14 Continual backprop and ReDo", r"continual backprop|\bredo\b|loss of plasticity|dormant|plasticity|shrink and perturb", None),
    ("15 Nested Learning, Titans, Hope",
     r"nested learning|titans|\bhope\b|learning to memorize|test[- ]time (memor|train)|continuum memory|self-modifying", None),
    ("16 Continual RL with online world models", r"world model|continual reinforcement|continual rl|model-based", None),
    ("17 Mechanism discovery / causal representation learning",
     r"causal|independent mechanism|mechanism|disentangl", None),
    ("18 Online Bayesian change-point detection", r"change[- ]?point|changepoint|run[- ]length|\bbocpd\b", None),
    ("19 Nonparametric Bayesian mixtures",
     r"dirichlet|chinese restaurant|\bcrp\b|nonparametric|non-parametric|infinite mixture|mixture of (gaussian|experts|tasks)|online mixture", None),
    ("20 Compositional lifelong learning", r"compositional|composition", None),
    ("21 Knowledge consolidation / MDL",
     r"minimum description length|\bmdl\b|consolidat|compress|kolmogorov", None),
    ("22 Learned routing and context inference",
     r"routing|router|context inference|mixture[- ]of[- ]experts|\bmoe\b|gating|latent cause|context[- ]dependent|task inference|task-agnostic", None),
    ("23 Recent papers citing ICL", None, "icl"),
]


def topic_hits(p):
    text = " ".join([(p.get("title") or ""), " ".join(p.get("tags") or []), p.get("id") or ""]).lower()
    hits = []
    for name, rx, special in TOPICS:
        if special == "icl":
            if any(s.startswith("lit/ICL_citations") or s == "papers_icl" for s in p["sources"]) and (
                    "icl" in " ".join(p.get("tags") or []).lower() or any(s.startswith("lit/ICL") for s in p["sources"])):
                hits.append(name)
        elif re.search(rx, text, re.I):
            hits.append(name)
    return hits


def esc(s):
    return str(s).replace("|", "\\|").replace("\n", " ")


def main():
    papers = [json.loads(l) for l in (KB / "papers_dedup.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    repos = {r["url_normalised"]: r for r in
             (json.loads(l) for l in (KB / "repos_dedup.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    rep = json.load(open(KB / "tools" / "dedup_report.json"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    rows = [row(p, repos) for p in papers]
    tmp = KB / "lit_matrix.csv.tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS, quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, KB / "lit_matrix.csv")

    cov = {c: sum(1 for r in rows if r[c] != NR and not r[c].endswith(": ") ) / len(rows) for c in COLS}
    # verified_source / venue_year always carry text; report separately-informative coverage
    cov["verified_source"] = sum(1 for r in rows if "verified:" in r["verified_source"] and not r["verified_source"].startswith("NOT")
                                 and r["verified_source"].startswith("verified")) / len(rows)

    # ---- README
    lines = []
    A = lines.append
    nconf = sum(len(p["conflicts"]) for p in papers)
    A("# Literature matrix and deduplicated knowledge base (LIT-MATRIX, session 2)\n")
    A("Everything here is generated by `kb/tools/` (re-run: `python3 kb/tools/dedup.py && python3 kb/tools/build_matrix.py`; "
      "standard library only). The inputs `kb/papers_*.jsonl` and `kb/repos_*.jsonl` are read, never modified. "
      "Nothing in the matrix is inferred: each cell is a verbatim field value, a verbatim sentence selected by a keyword rule, "
      "or `not recorded`.\n")
    A("Files: `papers_dedup.jsonl`, `repos_dedup.jsonl`, `lit_matrix.csv`, `tools/{litlib,dedup,build_matrix}.py`, "
      "`tools/dedup_report.json` (machine-readable stats, refused merges).\n")

    A("## 1. Counts before and after deduplication\n")
    A("| input | records |\n|---|---|")
    for k, v in rep["per_kb_file"].items():
        A(f"| kb/{k}.jsonl | {v} |")
    A(f"| **kb paper records total** | **{rep['papers_in_kb']}** |")
    for k, v in rep["ref_stubs_by_source"].items():
        A(f"| reference table: {k} | {v} |")
    A(f"| **reference-table entries total** | **{rep['ref_stubs_in']}** |")
    A(f"| **all inputs** | **{rep['papers_in_kb'] + rep['ref_stubs_in']}** |")
    A(f"| **deduplicated papers (papers_dedup.jsonl, lit_matrix rows)** | **{rep['papers_out']}** |\n")
    A(f"- {rep['groups_with_merges']} output records merge two or more inputs; "
      f"{rep['ref_only_records_out']} output records exist only because of a proposal/ICL reference table "
      "(no kb/papers_* record). They carry bibliographic fields only; every other schema field is null and their "
      "matrix cells read `not recorded`.")
    A("- `proposals/X2/papers_X2.jsonl` is a byte-identical copy of `kb/papers_X2.jsonl` and was not read twice.")
    A("- The H1 \"Citations\" table, the H3 \"Verified sources\" table, X1 Appendix section R (24 rows), the X2 B.2 list, "
      "the H2 section 14 list, X3 `refs_verified.md` and the 59-row ICL citation table (`lit/ICL_citations.md` section 4; "
      "only the 56 rows that carry an arXiv id or DOI are used, the others have a handle or none) were parsed by "
      "`litlib.py`. The X1 PROPOSAL \"References\" list has no titles or ids; its 24 lines were matched only by "
      "first-author surname + year, and only when exactly one record matched (recorded as source note "
      "`[author-year match only]`, no fields merged). Unresolved: "
      + "; ".join(f"`{u['ref']}` (candidates: {u['candidates'] or 'none'})" for u in rep["x1_author_year_unresolved"]) + ".")
    A(f"- Repositories: {rep['repos_in']} records ({', '.join(f'{k.split('_')[1]}={v}' for k, v in rep['repos_in_by_file'].items())}) "
      f"-> {rep['repos_out']} after dedupe by normalised URL (lowercase, scheme/www/.git/trailing slash and tree/blob suffix "
      "stripped). Commit SHAs are kept as a list `commit_shas` with the contributing file for each.\n")

    A("## 2. Matching and merge rules\n")
    A("1. Keys, in this order: verified DOI (lowercase, `doi.org` prefix stripped), arXiv id (version suffix stripped; also "
      "taken from `arxiv.org/abs|pdf` source URLs), normalised publication URL (scheme/www/fragment/`.pdf` removed, "
      "query kept; bibliographic-search and API-query URLs are not used as keys), normalised title (lowercase, accents, "
      "LaTeX commands, punctuation and whitespace removed; titles shorter than 12 normalised characters are not used).")
    A("2. Guard: a merge is **refused** when it would put two different DOIs or two different arXiv ids in one cluster. "
      f"{len(rep['refused_merges'])} refused merge(s): "
      + "; ".join(f"`{x['a']}` vs `{x['b']}` ({x['reason']})" for x in rep["refused_merges"])
      + ". (Same title, different DOI: the 1986 STOC conference paper and the 1989 JCSS journal version of Driscoll et al.; "
        "they are kept as two records.)")
    A("3. Merge: every non-null field is kept. The primary value of a field comes from the first contributing record in the order "
      "kb files (A,B,C,D,E,X2,icl) with verified records first, then reference tables. Other non-null differing values of "
      "free-text fields are kept under `alternates.<field>` with their source. Lists (`tags`) are unioned. `sources` lists every "
      "contributing file; `aliases` lists the other ids; `verification_notes` carries reference-table verification text.")
    A("4. Conflicts: for `venue`, `year`, `authors`, `status`, `verified`, `doi`, `arxiv_id`, disagreeing values are stored as "
      "`conflicts: [{field, a:{source,value}, b:{source,value}}]` (never silently resolved; the primary value is kept in the "
      "field but the conflict stays). Venue strings count as agreeing when equal, when one token set contains the other, "
      "when they carry the same volume(issue):page locator (abbreviated journal names), or when each token of the shorter one "
      "is a prefix of a token of the other; text in parentheses/brackets is ignored for this test. Authors agree when the "
      "surnames of the first three listed authors agree over the overlapping positions.")
    A("5. `verified` is true only if at least one contributing record is verified true and none contradicts; if one record says "
      "true and another false, the merged value is false and the pair is listed as a conflict. Reference-table entries "
      "count as verified only where that table says so (X3 status V; H3 \"fetched\"; H1 \"verified\"; X1 \"yes\"; X2 B.2 "
      "except entries it flags as partial; H2 except the one it says could not be verified); partial / \"could not verify\" "
      "entries and the ICL-table rows (no per-row verification flag) are null, not false.\n")

    A(f"## 3. Conflicts ({nconf} pairs in {sum(1 for p in papers if p['conflicts'])} records)\n")
    A("| id | field | value A (source) | value B (source) |\n|---|---|---|---|")
    for p in papers:
        for c in p["conflicts"]:
            A(f"| {esc(p['id'])} | {c['field']} | {esc(str(c['a']['value'])[:140])} ({esc(c['a']['source'])}) | "
              f"{esc(str(c['b']['value'])[:140])} ({esc(c['b']['source'])}) |")
    A("")
    A("Most year conflicts are the arXiv year versus the proceedings year; most status/venue conflicts are "
      "`preprint` (checked at the arXiv page) versus the published venue named by another team. They are listed, not resolved.\n")
    rc = [(r["url"], c) for r in repos.values() for c in r["conflicts"]]
    A(f"Repository conflicts: {len(rc)}" + ("" if not rc else "\n\n" + "\n".join(
        f"- {u}: {c['field']}: {c['a']['value']!r} ({c['a']['source']}) vs {c['b']['value']!r} ({c['b']['source']})" for u, c in rc)))
    A("")
    multi_sha = [r for r in repos.values() if len(r["commit_shas"]) > 1]
    A(f"Repositories with more than one commit SHA: {len(multi_sha)}" + "".join(
        f"\n- {r['url']}: " + ", ".join(f"{s['sha'][:10]} ({s['source']})" for s in r["commit_shas"]) for r in multi_sha))
    A("")

    A("## 4. Field-to-column mapping (exact rules)\n")
    A("`NR` = the literal string `not recorded`, written when the source field is null/empty or no sentence matches the rule.\n")
    A("| column | rule |\n|---|---|")
    rules = [
        ("citation", "`authors` (first 3, then `et al.`) + `(year)` + `title`; fields that are null are omitted; NR if all null."),
        ("venue_year", "`venue` + `year` (year appended only if not already inside `venue`) + `[status]`; NR if venue and year are null."),
        ("verified_source", "`verified` rendered as `verified` / `NOT verified` / `verification not recorded`, followed by `doi:`, `arXiv:` and `source_url`; for reference-table-only records the table's verification note replaces the URL."),
        ("architecture", "`mechanism` verbatim."),
        ("learning_objective", "`problem` verbatim (setting / what is known at train and test time)."),
        ("memory_access_assumptions", "`stores_history` verbatim."),
        ("task_identity_assumptions", "`task_identity` verbatim."),
        ("parameter_growth", "`param_growth` verbatim."),
        ("persistent_storage_growth", "No schema field records storage growth. The cell holds only those sentences of `stores_history` and `param_growth` that contain a growth/size keyword (grow, per task, per sample, linear in, O(, bounded, constant, sublinear, bytes, MB, GB, buffer, rank, memory size, ...), verbatim; otherwise NR. See `KW_STORAGE` in build_matrix.py."),
        ("guarantee_type", "`guarantees` verbatim."),
        ("generalization_evidence", "Sentences of `evidence` matching `KW_GENERAL` (generalis/ze, held-out, unseen, OOD, transfer, zero-shot, test accuracy/set, new/novel tasks), verbatim; NR if none or if `evidence` begins with `theory only` / `none` / `no experiments`."),
        ("plasticity_evidence", "Sentences of `evidence` matching `KW_PLAST` (plasticity, forward transfer, learn new, new tasks, adapt, intransigence, just-learned, stability-plasticity), verbatim; NR otherwise (same theory-only exception)."),
        ("experiment_scale", "First two sentences of `evidence` containing a digit or a scale keyword (benchmark/dataset names, tasks, seeds, parameters, layers, samples, GPU, scale); if `evidence` begins with `theory only` / `none` / `no experiments`, the whole `evidence` text."),
        ("code_availability", "`code` verbatim (list joined by `; `); if the URL matches a record in `repos_dedup.jsonl`, `[repo record: commit <sha10>; reproduced=<value>]` is appended. NR when `code` is null (a null `code` means the team recorded none, not that none exists)."),
        ("known_limitations", "`failure_modes` verbatim."),
        ("relevance_to_cam", "`relevance_to_cam` verbatim."),
    ]
    for c, r in rules:
        A(f"| {c} | {r} |")
    A("\nThe full `evidence`, `notes_by`, `tags`, `alternates` and conflict details stay in `papers_dedup.jsonl`; the CSV is "
      "a derived view and loses information that the keyword rules do not select.\n")

    A("## 5. Per-column coverage (fraction of rows not `not recorded`)\n")
    A(f"Rows: {len(rows)}. Reference-table-only records ({rep['ref_only_records_out']}) cannot fill the content columns, "
      f"so the fraction among rows backed by a kb record ({len(rows) - rep['ref_only_records_out']}) is also shown.\n")
    kbrows = [r for r, p in zip(rows, papers) if any(s.startswith("papers_") for s in p["sources"])]
    A("| column | all rows | kb-backed rows |\n|---|---|---|")
    for c in COLS:
        if c == "verified_source":
            f_all = sum(1 for r in rows if r[c].startswith("verified:")) / len(rows)
            f_kb = sum(1 for r in kbrows if r[c].startswith("verified:")) / len(kbrows)
            A(f"| {c} (starts with `verified`) | {f_all:.3f} | {f_kb:.3f} |")
        else:
            f_all = sum(1 for r in rows if r[c] != NR) / len(rows)
            f_kb = sum(1 for r in kbrows if r[c] != NR) / len(kbrows)
            A(f"| {c} | {f_all:.3f} | {f_kb:.3f} |")
    A("")

    A("## 6. Unverified records\n")
    unv = [p for p in papers if p.get("verified") is not True]
    A(f"{len(unv)} of {len(papers)} records are not verified (verified false: "
      f"{sum(1 for p in papers if p.get('verified') is False)}; no verification recorded or only partial: "
      f"{sum(1 for p in papers if p.get('verified') is None)}).\n")
    A("| id | verified | sources | note |\n|---|---|---|---|")
    for p in unv:
        note = "; ".join(n["note"][:110] for n in p.get("verification_notes", [])[:1])
        A(f"| {esc(p['id'])} | {p.get('verified')} | {esc(', '.join(p['sources'])[:90])} | {esc(note)} |")
    A("")

    A("## 7. Coverage of the 23 deep-investigation topics (DIRECTIVE Part 5 section 9)\n")
    A("Counts are records whose **title, tags or id** match the topic's regular expression (see `TOPICS` in build_matrix.py; "
      "a record can match several topics; matching is lexical, so false positives and misses are possible, e.g. topic 3 and 17 "
      "use broad words). Zero or one match flags a gap for the synthesis team. Topic 23 is every record that comes from "
      "`lit/ICL_citations.md` or `papers_icl.jsonl`.\n")
    A("| topic | n | ids |\n|---|---|---|")
    tcount = {}
    for name, _, _ in TOPICS:
        ids = [p["id"] for p in papers if name in topic_hits(p)]
        tcount[name] = ids
        A(f"| {name} | {len(ids)} | {esc(', '.join(ids)) if ids else '**none**'} |")
    gaps = [n for n, i in tcount.items() if len(i) <= 1]
    A(f"\nTopics with at most one matching record: {', '.join(gaps) if gaps else 'none'}.")
    A("Targets named in the directive that need a record to exist, not just a keyword match (check by id in the table above): "
      "the table lists what the lexical rule found; absence there means no title/tag/id contains the term.\n")
    text = "\n".join(lines) + "\n"
    tmp = KB / "LIT_MATRIX_README.md.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, KB / "LIT_MATRIX_README.md")
    print("rows", len(rows), "conflicts", nconf, "unverified", len(unv))
    for n, i in tcount.items():
        print(len(i), n)
    print({c: round(sum(1 for r in rows if r[c] != NR) / len(rows), 3) for c in COLS})


if __name__ == "__main__":
    main()

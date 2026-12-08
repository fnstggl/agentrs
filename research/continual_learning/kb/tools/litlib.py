"""Shared normalisers and reference-table parsers for the literature dedupe (LIT-MATRIX, session 2).

Pure standard library. Run from anywhere; paths are resolved relative to this file.
"""
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # research/continual_learning
KB = ROOT / "kb"


# ----------------------------------------------------------------------------- normalisers
def strip_accents(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def norm_title(t):
    """lowercase, drop LaTeX commands/maths delimiters, accents, punctuation and whitespace."""
    if not t:
        return ""
    t = re.sub(r"\\[a-zA-Z]+", "", t)
    t = t.replace("$", "")
    t = strip_accents(t).lower()
    return re.sub(r"[^a-z0-9]", "", t)


def norm_doi(d):
    if not d:
        return None
    d = d.strip().lower()
    d = re.sub(r"^https?://(dx\.)?doi\.org/", "", d)
    d = re.sub(r"^doi:\s*", "", d)
    d = d.rstrip(".,;)")
    return d or None


ARXIV_NEW = re.compile(r"(\d{4}\.\d{4,5})(v\d+)?")
ARXIV_OLD = re.compile(r"([a-z\-]+(?:\.[A-Z]{2})?/\d{7})(v\d+)?")


def norm_arxiv(a):
    if not a:
        return None
    a = str(a).strip()
    a = re.sub(r"^https?://arxiv\.org/(abs|pdf)/", "", a)
    a = re.sub(r"^arxiv:\s*", "", a, flags=re.I)
    a = re.sub(r"\.pdf$", "", a)
    m = ARXIV_NEW.fullmatch(a) or ARXIV_OLD.fullmatch(a)
    return m.group(1) if m else None


def norm_url(u):
    """Normalised publication URL, or None when the URL is a generic query/API/search URL."""
    if not u or not isinstance(u, str):
        return None
    u = u.strip()
    m = re.match(r"https?://arxiv\.org/(?:abs|pdf)/([^?#\s]+?)(?:\.pdf)?(?:v\d+)?$", u)
    if m:
        return "arxiv:" + m.group(1)
    if re.search(r"[?&](query[a-z.]*|q|search)=", u) or "/search" in u:
        return None
    m = re.match(r"https?://(?:dx\.)?doi\.org/(10\..+)$", u)
    if m:
        return "doi:" + m.group(1).lower().rstrip("/")
    u = re.sub(r"^https?://(www\.)?", "", u.lower())
    u = re.sub(r"#.*$", "", u)
    base, _, q = u.partition("?")
    q = "&".join(sorted(p for p in q.split("&") if p and not p.startswith("utm_")))
    u = re.sub(r"\.pdf$", "", base).rstrip("/")
    u = re.sub(r"\.git$", "", u)
    u = u + ("?" + q if q else "")
    if u.count("/") == 0:           # bare host: not a publication URL
        return None
    return u


def first_surname(a):
    if not a:
        return ""
    a = a.strip()
    if "," in a:
        a = a.split(",")[0]
    else:
        a = a.split()[-1] if a.split() else ""
    return re.sub(r"[^a-z]", "", strip_accents(a).lower())


def surnames(authors, n=3):
    out = []
    for a in authors or []:
        if re.search(r"et\s*al", a, re.I) and len(a) < 8:
            continue
        s = first_surname(re.sub(r"\s*et al\.?$", "", a))
        if s:
            out.append(s)
        if len(out) >= n:
            break
    return out


_VENUE_ALIAS = [
    (r"neural information processing systems|\bnips\b|neurips", "neurips"),
    (r"international conference on machine learning|\bicml\b", "icml"),
    (r"learning representations|\biclr\b", "iclr"),
    (r"proceedings of the national academy of sciences|\bpnas\b", "pnas"),
    (r"artificial intelligence and statistics|\baistats\b", "aistats"),
    (r"computer vision and pattern recognition|\bcvpr\b", "cvpr"),
    (r"conference on learning theory|\bcolt\b", "colt"),
    (r"arxiv", "arxiv"),
]
_STOP = {"proceedings", "conference", "international", "the", "of", "on", "and", "in", "journal", "workshop",
         "pp", "vol", "pmlr", "proc", "preprint", "transactions", "for", "with", "annual", "meeting"}


def venue_tokens(v):
    if not v:
        return set()
    s = strip_accents(v).lower()
    s = re.sub(r"\([^)]*\)", " ", s) if re.sub(r"\([^)]*\)", " ", s).strip() else s
    s = re.sub(r"\[[^\]]*\]", " ", s)
    toks = set()
    for pat, name in _VENUE_ALIAS:
        if re.search(pat, s):
            toks.add(name)
            s = re.sub(pat, " ", s)
    toks |= {w for w in re.findall(r"[a-z]{3,}", s) if w not in _STOP}
    return toks


def venues_compatible(a, b):
    """True when venue strings are equal or one refines the other (token subset / large overlap)."""
    ta, tb = venue_tokens(a), venue_tokens(b)
    if not ta or not tb:
        return True
    if ta <= tb or tb <= ta:
        return True
    # same volume(issue):page locator => same journal item, only the journal name is abbreviated
    loc = lambda x: set(re.findall(r"\d+(?:\(\d+\))?[:]\s*\d+", x.replace("\u2013", "-")))
    if loc(a) & loc(b):
        return True
    # abbreviation: every token of the smaller set is a >=3-char prefix of / prefixed by a token of the other
    small, big = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
    if all(any(x.startswith(y[:3]) and (x.startswith(y.rstrip(".")) or y.startswith(x)) for y in big) for x in small):
        return True
    return len(ta & tb) / len(ta | tb) >= 0.5


def authors_compatible(a, b):
    sa, sb = surnames(a), surnames(b)
    n = min(len(sa), len(sb))
    if n == 0:
        return True
    return sa[:n] == sb[:n]


# ----------------------------------------------------------------------------- reference-table parsers
DOI_RE = re.compile(r"(10\.\d{4,9}/[^\s,;\]|`]+)")
ARX_RE = re.compile(r"arxiv[:\s/]*(?:abs/)?\s*(\d{4}\.\d{4,5}|[a-z\-]+/\d{7})", re.I)


def _bal(d):
    d = d.rstrip(".")
    while d.endswith(")") and d.count(")") > d.count("("):
        d = d[:-1].rstrip(".")
    return d


def _clean_ids(text):
    dois = [norm_doi(_bal(m)) for m in DOI_RE.findall(text)]
    arx = [norm_arxiv(m) for m in ARX_RE.findall(text)]
    return (dois[0] if dois else None), (arx[0] if arx else None)


def _strip_ids(text):
    t = DOI_RE.sub(" ", text)
    t = re.sub(r"arxiv[:\s/]*(?:abs/)?\s*(\d{4}\.\d{4,5}|[a-z\-]+/\d{7})", " ", t, flags=re.I)
    t = re.sub(r"\bdoi\b:?", " ", t, flags=re.I)
    return t


def _year(text):
    m = re.search(r"\b(19[3-9]\d|20[0-3]\d)\b", _strip_ids(text))
    return int(m.group(1)) if m else None


def _split_authors(s):
    s = re.sub(r"\bet\.? al\.?", "", s)
    s = s.replace(" and ", ", ").replace(" & ", ", ")
    parts = [p.strip(" .") for p in s.split(",")]
    return [p for p in parts if p and len(p) > 1]


def _venue_after(text):
    t = _strip_ids(text)
    t = re.sub(r"\(\s*\)", " ", t)
    t = re.sub(r"\s+", " ", t).strip(" .,;()")
    return t or None


def _rows(path, header_startswith, stop_at_blank_after=True):
    """Yield cells of markdown table rows following a header line that starts with header_startswith."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    on = False
    for ln in lines:
        if not on:
            if ln.startswith(header_startswith):
                on = True
            continue
        if not ln.startswith("|"):
            if on and ln.strip() == "" and stop_at_blank_after:
                break
            continue
        if re.match(r"^\|[-| ]+\|$", ln):
            continue
        cells = [c.strip() for c in ln.replace("\\|", "\x00").strip().strip("|").split("|")]
        yield [c.replace("\x00", "|") for c in cells]


def _stub(source, key, raw, title, authors, year, venue, doi, arx, verified, note):
    if venue and re.fullmatch(r"\d{4}", venue.strip()):
        venue = None
    return {"ref_key": key, "title": title, "authors": authors or None, "year": year, "venue": venue,
            "doi": doi, "arxiv_id": arx, "verified": verified, "verification_note": note,
            "source": source, "raw": raw}


def _vmap_status(s):
    s0 = s.lower()
    if re.search(r"could not verify|not verified|\bno\b", s0) and "partially" not in s0:
        return None, s
    if "partial" in s0 or s0.strip() in {"p"}:
        return None, s
    if re.match(r"^(v|yes|verified)", s0):
        return True, s
    return None, s


def parse_x3(root=ROOT):
    src = "proposals/X3/refs_verified.md"
    out = []
    for c in _rows(root / src, "| key | status"):
        key, st, cit = c[0], c[1], c[2]
        fetched = c[3] if len(c) > 3 else ""
        content = c[4] if len(c) > 4 else ""
        parts = cit.split("*")
        if len(parts) >= 3:
            authors, title, rest = parts[0], parts[1], "*".join(parts[2:])
        else:
            continue
        doi, arx = _clean_ids(cit)
        v = True if st.strip() == "V" else None
        note = f"X3 status {st.strip()}; fetched: {fetched}; checked: {content}"
        out.append(_stub(src, key, cit, title.strip(" ."), _split_authors(authors.strip(" .")),
                         _year(rest), _venue_after(rest), doi, arx, v, note))
    return out


def _parse_quoted(source, rows, key_i, ref_i, status_i, status_fn, note_prefix):
    out = []
    for c in rows:
        ref = c[ref_i]
        m = re.search(r"[\"“](.+?)[\"”]", ref)
        if not m:
            continue
        title = m.group(1).strip(" .,")
        authors = ref[:m.start()].strip(" ,")
        rest = ref[m.end():]
        doi, arx = _clean_ids(ref)
        v, note = status_fn(c[status_i]) if status_i is not None else (None, "")
        out.append(_stub(source, c[key_i] if key_i is not None else None, ref, title,
                         _split_authors(authors), _year(rest) or _year(ref), _venue_after(rest), doi, arx, v,
                         f"{note_prefix}: {note}"))
    return out


def parse_h3(root=ROOT):
    src = "proposals/H3/PROPOSAL.md"
    rows = list(_rows(root / src, "| key | reference"))
    return _parse_quoted(src + " (Verified sources)", rows, 0, 1, 3,
                         lambda s: (True, s), "H3 verification (fetched)")


def parse_h1(root=ROOT):
    src = "proposals/H1/PROPOSAL.md"
    rows = list(_rows(root / src, "| key | reference"))
    rows = [r for r in rows if len(r) >= 4]
    return _parse_quoted(src + " (Citations)", rows, 0, 1, 3, _h1_status, "H1 status")


def _h1_status(s):
    s0 = s.lower()
    if "could not verify" in s0 or "partially" in s0:
        return None, s
    if s0.startswith("verified"):
        return True, s
    return None, s


def parse_x1_appendix(root=ROOT):
    src = "proposals/X1/APPENDIX_PROOFS.md"
    rows = [r for r in _rows(root / src, "| ref | verified") if len(r) >= 3]
    out = []
    for c in rows:
        ref = c[0]
        m = re.search(r"[\"“](.+?)[\"”]", ref)
        if not m:
            continue
        title = m.group(1).strip(" .,")
        authors = ref[:m.start()].strip(" ,")
        authors = re.sub(r"\s*&\s*", ", ", authors)
        rest = ref[m.end():]
        fetched = c[2]
        doi, arx = _clean_ids(ref + " " + fetched)
        v = True if c[1].lower().startswith("yes") else None
        out.append(_stub(src + " (section R)", None, ref, title, _split_authors(authors), _year(rest),
                         _venue_after(re.sub(r"(\.|;)\s*(The full text|Cited only|abstract:).*$", "", rest)), doi, arx, v,
                         f"X1 verified={c[1]}; fetched: {fetched[:160]}"))
    return out


def parse_x1_refs(root=ROOT):
    """Author-year-venue bullets without titles (attach-only; matched weakly by first surname + year)."""
    src = "proposals/X1/PROPOSAL.md (References)"
    txt = (root / "proposals/X1/PROPOSAL.md").read_text(encoding="utf-8")
    sec = txt.split("\n## References", 1)[1] if "\n## References" in txt else ""
    out = []
    for ln in sec.splitlines():
        m = re.match(r"- (.+?) (\d{4}),", ln)
        if m:
            names = re.sub(r"\bet al\.?", "", m.group(1)).replace("&", ",")
            out.append({"first_surname": first_surname(names.split(",")[0].split(" and ")[0]),
                        "year": int(m.group(2)), "source": src, "raw": ln[2:]})
    return out


def parse_x2(root=ROOT):
    src = "proposals/X2/PROPOSAL.md"
    txt = (root / src).read_text(encoding="utf-8")
    sec = txt.split("### B.2 References", 1)[1].split("Not cited although named", 1)[0]
    entries, cur = [], None
    for ln in sec.splitlines():
        if ln.startswith("- "):
            if cur:
                entries.append(cur)
            cur = ln[2:]
        elif cur is not None and ln.startswith("  "):
            cur += " " + ln.strip()
    if cur:
        entries.append(cur)
    out = []
    for e in entries:
        m = re.match(r"^(.*?)\((\d{4})\)\.\s*(.*)$", e)
        if not m:
            continue
        auth_raw, year, rest = m.group(1), int(m.group(2)), m.group(3)
        pairs = re.findall(r"([^,()]+?),\s*((?:[A-Z]\.\s?)+)", auth_raw)
        authors = [f"{i.strip()} {s.strip()}" for s, i in pairs]
        if "et al" in auth_raw:
            authors.append("et al.")
        if not authors:
            authors = _split_authors(auth_raw)
        tm = re.match(r"^\*(.+?)\*\.?\s*(.*)$", rest)
        if tm:                                   # book style: *Title*. Publisher
            title, tail = tm.group(1), tm.group(2)
        else:
            tm = re.match(r"^(.+?)\.\s+\*(.+)$", rest)
            if not tm:
                continue
            title, tail = tm.group(1), "*" + tm.group(2)
        tail = re.sub(r"\[(PR|PP)\]|\[book;.*?\]|\(closest.*?\)|\(latent-cause.*?\)|\(WTA.*", " ", tail, flags=re.S)
        tail_ids = e
        doi, arx = _clean_ids(tail_ids)
        partial = "partially verified" in e or "not fetched" in e
        out.append(_stub(src + " (B.2)", None, e, title.strip(" ."), authors, year,
                         _venue_after(tail.replace("*", "")), doi, arx, None if partial else True,
                         "X2 B.2: metadata checked by verification pass" + ("; flagged partial" if partial else "")))
    return out


def parse_h2(root=ROOT):
    src = "proposals/H2/PROPOSAL.md"
    txt = (root / src).read_text(encoding="utf-8")
    sec = txt.split("## 14. Sources actually checked", 1)[1].split("* `[CODE]`", 1)[0]
    out = []
    for blk in re.split(r"\n(?=\* )", sec):
        m = re.match(r"\* (.+?)\.\s*\*(.+?)\.?\*\s*(.*)", blk.replace("\n", " "), re.S)
        if not m:
            continue
        authors, title, rest = m.group(1), m.group(2), m.group(3)
        doi, arx = _clean_ids(rest)
        could_not = "could not be verified" in rest.replace("*", "")
        out.append(_stub(src + " (section 14)", None, blk.strip(), title.strip(" ."), _split_authors(authors),
                         _year(rest), _venue_after(rest.split("`[")[0]), doi, arx,
                         None if could_not else True, "H2 sources actually checked" +
                         ("; H2 could not verify the directive's venue" if could_not else "")))
    return out


def parse_icl(root=ROOT):
    src = "lit/ICL_citations.md"
    out = []
    for c in _rows(root / src, "| # | title | first author", stop_at_blank_after=False):
        if len(c) < 10:
            continue
        idn, title, fa, year, venue, ids, cls = c[0], c[1], c[2], c[3], c[4], c[5], c[6]
        doi, arx = None, None
        for tok in re.split(r"\s+/\s+", ids):
            tok = tok.strip()
            if re.fullmatch(r"\d{4}\.\d{4,5}", tok):
                arx = tok
            elif tok.startswith("10."):
                doi = norm_doi(tok)
        if not (doi or arx):
            continue
        fa = fa.replace("(OpenAlex)", "").strip()
        out.append(_stub(src + " (table 4)", idn, " | ".join(c), title, _split_authors(fa) if fa else None,
                         int(year) if year.isdigit() else None, None if venue in ("-", "–", "") else venue,
                         doi, arx, None,
                         f"ICL citation graph row; class={cls}; basis={c[8]}; file states all listed papers were fetched; per-row verification not recorded"))
    return out


def all_ref_stubs(root=ROOT):
    return (parse_x3(root) + parse_h3(root) + parse_h1(root) + parse_x1_appendix(root) + parse_x2(root) +
            parse_h2(root) + parse_icl(root))

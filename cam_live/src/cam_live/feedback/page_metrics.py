"""cam_live.feedback.page_metrics — environmental measurements read from ordinary web pages (directive 2026-12-03 §19,
"browser-based environmental feedback").

Input: a structured browser page observation (``harness.perception.Perception.page``: title, URL, the visible-text
digest, interactive elements with roles and accessible names, tables, headings, and the quantities perception already
parsed from ``Label: value`` lines, definition lists and tables). Output: ``PageMetric`` candidates — what number is
shown, under which words, in which section, how confidently — with a *locator* that finds the same measurement again
on a later observation of the page. There is no site-specific code: the patterns are the ways pages generally show
counts:

    labelled        ``Visitors: 1,234``, ``Stars 45``, ``Comments (4)``           (perception kv / text, element names)
    count_noun      ``1,234 views``, ``57 points by ... | 12 comments``, ``3 answers``
    card            a line holding only a number next to a short label line       (dashboards: ``Visitors`` / ``1,234``)
    table           numeric cells named by row label and column header           (perception tables)

Nothing is invented: a metric exists only if its number is on the page. Time expressions (``3 hours ago``), dates,
amounts with a currency sign inside a phrase, and numbers glued to words (``alice123``) are not counts; list items are
never enumerated per person. Absence on a later page is reported as missing (unavailable), never as 0.
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode

_NUMTOK = r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(?P<mult>[kKmMbB](?![A-Za-z]))?"
_COUNT_NOUN = re.compile(r"(?<![\w.,/:#@$€£¥+\-])" + _NUMTOK + r"\s+(?P<noun>[A-Za-z][A-Za-z\-']{1,24})(?P<noun2>\s+[A-Za-z][A-Za-z\-]{2,24})?")
_LABEL_NUM = re.compile(r"^\s*(?P<label>[A-Za-z][A-Za-z \-'&/]{1,40}?)\s*(?:[:=]\s*|\(\s*|\[\s*|\s+)" + _NUMTOK +
                        r"\s*[\)\]]?\s*$")
_ONLY_NUM = re.compile(r"^\s*[$€£¥]?\s*" + _NUMTOK + r"\s*(?P<unit>%|[A-Za-z]{1,4})?\s*$")
_SHORT_LABEL = re.compile(r"^[A-Za-z][A-Za-z \-'&/]{1,40}$")
_MULT = {"k": 1e3, "K": 1e3, "m": 1e6, "M": 1e6, "b": 1e9, "B": 1e9}

#: words after a number that make it a time, a date, a position or a quantity of text rather than a count of
#: environmental consequences (a fixed list of English function words and time units - not a list of metrics)
NOT_COUNTS = frozenset("""
second seconds sec secs s minute minutes min mins m hour hours hr hrs h day days d week weeks wk wks w month months mo
year years yr yrs y ago am pm a an the of and or to in on at by for from with per x px pt em rem vh vw st nd rd th
jan feb mar apr may jun jul aug sep sept oct nov dec january february march april june july august september october
november december mon tue wed thu fri sat sun monday tuesday wednesday thursday friday saturday sunday more less than
out new old left remaining others other is are was were be been time times
""".split())


def _num(m: Mapping[str, Any]) -> Optional[float]:
    try:
        v = float(str(m["num"]).replace(",", ""))
    except (TypeError, ValueError):
        return None
    mult = m.get("mult")
    if mult:
        v *= _MULT.get(mult, 1.0)
    return v if math.isfinite(v) else None


def lemma(word: str) -> str:
    """Singular form of an English noun for key matching (``replies`` -> ``reply``, ``views`` -> ``view``)."""
    w = word.lower().strip("'")
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith(("sses", "shes", "ches", "xes")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def key_of(label: str) -> str:
    words = [w for w in re.split(r"[^A-Za-z]+", label) if w]
    if not words:
        return ""
    words[-1] = lemma(words[-1])
    return "_".join(w.lower() for w in words[:4])[:48]


def canonical_url(url: str) -> str:
    """The page's identity: scheme, host (without ``www.``), path, and query without tracking parameters or
    fragment."""
    try:
        p = urlsplit(url)
    except ValueError:
        return url
    q = [(k, v) for k, v in parse_qsl(p.query, keep_blank_values=True)
         if not k.lower().startswith(("utm_", "fbclid", "gclid", "ref", "source"))]
    host = (p.hostname or "").lower()
    host = host[4:] if host.startswith("www.") else host
    netloc = host + (f":{p.port}" if p.port else "")
    return urlunsplit((p.scheme.lower(), netloc, p.path or "/", urlencode(q), ""))


def site_key(url: str) -> str:
    host = urlsplit(url).hostname or "site"
    host = host[4:] if host.startswith("www.") else host
    return re.sub(r"[^a-z0-9]+", "_", host.lower()).strip("_") or "site"


@dataclass
class PageMetric:
    key: str                   # semantic key on the page ("view", "comment", "point", "visitor", "table.by_page.home.view")
    label: str                 # the words shown with the number
    value: float
    pattern: str               # labelled | count_noun | card | table | element
    context: str = ""          # nearest preceding heading (section) - disambiguates repeated keys
    ordinal: int = 0           # occurrence of (key, context) in document order
    confidence: float = 0.7
    literal: str = ""
    unit: str = ""

    @property
    def locator(self) -> Dict[str, Any]:
        return {"key": self.key, "context": self.context, "ordinal": self.ordinal, "pattern": self.pattern}

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PageView:
    """What an extractor reads from one page observation."""
    url: str
    title: str = ""
    lines: List[str] = field(default_factory=list)
    headings: List[str] = field(default_factory=list)
    elements: List[Dict[str, Any]] = field(default_factory=list)
    tables: List[Dict[str, Any]] = field(default_factory=list)
    kv: List[Tuple[str, float, str]] = field(default_factory=list)     # (label, value, literal) parsed by perception
    http_status: int = 0

    @classmethod
    def from_observation(cls, obs: Any) -> "PageView":
        """From ``contracts.Observation`` (or its dict) of kind ``page`` in full mode."""
        d = obs if isinstance(obs, Mapping) else obs.to_dict()
        data = d.get("data") or {}
        text = str(d.get("text") or "")
        body = text.split("\n-- controls --\n", 1)[0].split("\n")
        url = str(data.get("url") or (d.get("provenance") or {}).get("uri") or "")
        lines = body[2:] if len(body) >= 2 and body[1].strip() == url.strip() else body
        heads = [str(o.get("text") or "") for o in (data.get("outline") or []) if o.get("kind") == "heading"]
        kv = []
        prefix_skip = ("page.",)
        for q in d.get("quantities") or []:
            name = str(q.get("name") or "")
            if not name.startswith(prefix_skip) or q.get("value") is None:
                continue
            kv.append((name, float(q["value"]), str(q.get("unit") or "")))
        return cls(url=url, title=str(data.get("title") or ""), lines=[x for x in lines if x.strip()],
                   headings=[h for h in heads if h], elements=list(data.get("elements") or []),
                   tables=list(data.get("tables") or []), kv=kv, http_status=int(data.get("http_status") or 0))


def extract(view: PageView, max_metrics: int = 64) -> List[PageMetric]:
    """Every count the page shows, with its locator (see module doc)."""
    out: List[PageMetric] = []
    heads = set(h.strip() for h in view.headings)
    context = ""
    seen_lines: set = set()

    def add(key: str, label: str, value: Optional[float], pattern: str, conf: float, literal: str,
            unit: str = "") -> None:
        if not key or value is None or len(out) >= max_metrics:
            return
        out.append(PageMetric(key=key, label=label.strip()[:80], value=float(value), pattern=pattern,
                              context=context[:60], confidence=conf, literal=literal[:60], unit=unit))

    lines = view.lines
    for i, raw in enumerate(lines):
        line = raw.strip()
        if line in heads and not _ONLY_NUM.match(line):
            # a section starts; its name without its numbers ("3 Answers" -> "# Answers") stays the same when the
            # counts in it change, so it can identify the section on a later observation; the heading itself is
            # still read for counts below
            context = re.sub(r"\d[\d,.]*\s*[kKmM]?", "#", line)
        if not line or line in seen_lines and len(line) < 3:
            continue
        m = _LABEL_NUM.match(line)
        if m and lemma(m.group("label").split()[-1]) not in NOT_COUNTS:
            add(key_of(m.group("label")), m.group("label"), _num(m.groupdict()), "labelled", 0.85, line)
            continue
        m = _ONLY_NUM.match(line)
        if m:                                       # a card: the number's label is the short line next to it
            v = _num(m.groupdict())
            prev = lines[i - 1].strip() if i > 0 else ""
            nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
            lab = prev if _SHORT_LABEL.match(prev or "-") and not _ONLY_NUM.match(prev) else \
                (nxt if _SHORT_LABEL.match(nxt or "-") and not _ONLY_NUM.match(nxt) else "")
            if lab and lemma(lab.split()[-1]) not in NOT_COUNTS:
                add(key_of(lab), lab, v, "card", 0.6, line, m.group("unit") or "")
            continue
        for m in _COUNT_NOUN.finditer(line):
            noun = m.group("noun")
            if lemma(noun) in NOT_COUNTS or noun.lower() in NOT_COUNTS:
                continue
            before = line[:m.start()].rstrip()
            if before.lower().endswith(("of", "/", "out of")):  # a scale's maximum ("4.6 out of 5 stars")
                continue
            if noun[:1].isupper() and re.search(r"[A-Za-z][A-Za-z'\-]*$", before):
                continue                                         # "Watch 12 Fork 3": the next control's label
            
            nxt = line[m.end():m.end() + 6].strip().lower()
            if nxt.startswith("ago"):
                continue
            label = noun
            two = m.group("noun2")
            if two and lemma(two.strip()) not in NOT_COUNTS and two.strip().lower() not in NOT_COUNTS \
                    and noun.lower() in ("unique", "total", "page", "new", "active", "returning", "daily", "monthly"):
                label = f"{noun}{two}"
            add(key_of(label), label, _num(m.groupdict()), "count_noun", 0.7, m.group(0))
    context = ""
    for e in view.elements:                         # counts in control names: "Like (24)", "Star 45", "12 comments"
        name = str(e.get("name") or "").strip()
        if not name or len(name) > 60:
            continue
        m = _LABEL_NUM.match(name)
        if m and lemma(m.group("label").split()[-1]) not in NOT_COUNTS:
            add(key_of(m.group("label")), m.group("label"), _num(m.groupdict()), "element", 0.8, name)
            continue
        m = _COUNT_NOUN.search(name)
        if m and m.start() == 0 and lemma(m.group("noun")) not in NOT_COUNTS:
            add(key_of(m.group("noun")), m.group("noun"), _num(m.groupdict()), "element", 0.75, name)
    context = ""
    text_found = {(pm.key, pm.value) for pm in out}
    for name, value, unit in view.kv:               # tables / definition lists / "Label: value" parsed by perception
        parts = name.split(".")
        if unit and lemma(unit.split()[0]) in NOT_COUNTS:
            continue                                # "Asked: 2 days ago" is a time, not a count
        if len(parts) >= 4:                         # page.<path>.<table>.<row>[.<col>]
            add("table." + ".".join(parts[2:])[:60], " ".join(parts[2:]), value, "table", 0.85, "", unit)
        elif len(parts) == 3 and (key_of(parts[2].replace("_", " ")), value) not in text_found:
            add(key_of(parts[2].replace("_", " ")), parts[2].replace("_", " "), value, "labelled", 0.85, "", unit)
    # de-duplicate: the same (key, value) found by two patterns in the same section counts once (highest confidence)
    best: Dict[Tuple[str, str, float], PageMetric] = {}
    order: List[Tuple[str, str, float]] = []
    for pm in out:
        k = (pm.key, pm.context, pm.value)
        if k not in best:
            order.append(k)
            best[k] = pm
        elif pm.confidence > best[k].confidence:
            best[k] = pm
    res = [best[k] for k in order]
    counts: Dict[Tuple[str, str], int] = {}
    for pm in res:
        c = counts.get((pm.key, pm.context), 0)
        pm.ordinal = c
        counts[(pm.key, pm.context)] = c + 1
    return res


def match(locators: Sequence[Mapping[str, Any]], found: Sequence[PageMetric]) -> List[Optional[PageMetric]]:
    """For each remembered locator, the metric on a new observation of the page that is the same measurement: same
    key and section, then the same occurrence; else same key and occurrence in any section (a re-arranged page).
    None when it is no longer shown (missing, not 0)."""
    out: List[Optional[PageMetric]] = []
    used: set = set()
    for loc in locators:
        hit = None
        for strict in (True, False):
            cands = [pm for pm in found if id(pm) not in used and pm.key == loc.get("key")
                     and (not strict or pm.context == loc.get("context", ""))]
            if not cands:
                continue
            o = int(loc.get("ordinal", 0))
            hit = cands[o] if o < len(cands) else (cands[0] if len(cands) == 1 else None)
            if hit is not None:
                break
        if hit is not None:
            used.add(id(hit))
        out.append(hit)
    return out


def page_id(url: str) -> str:
    return "page_" + hashlib.sha256(canonical_url(url).encode()).hexdigest()[:16]

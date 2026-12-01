"""Page extraction for the web executor: main text (trafilatura), metadata, links, and the signals that decide
whether a page needs a JavaScript render or is a bot challenge.

trafilatura is the primary extractor for HTML (main content as Markdown, tables kept, boilerplate dropped). When it
finds nothing, the visible text of the body is used instead (BeautifulSoup, already a CAM dependency). PDFs are read
with pypdf, JSON / text / Markdown / CSV are passed through. Images and other binary content are not extracted.
"""
from __future__ import annotations

import io
import json
import re
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from urllib.parse import urljoin, urlsplit, urlunsplit

from .vendor.hermes_truncate import (MAX_STORED_TEXT_CHARS, binary_payload_kind, convert_base64_images_to_links,
                                     identify_binary_bytes)

MAX_LINKS = 150


@dataclass
class Extracted:
    title: str = ""
    text: str = ""
    links: List[Dict[str, str]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    kind: str = "html"                     # html | pdf | json | text | binary
    extractor: str = ""                    # trafilatura | body_text | pypdf | passthrough
    needs_js: bool = False                 # the HTML looks like a JavaScript application shell
    challenge: str = ""                    # why the page looks like a bot challenge ("" = it does not)
    note: str = ""


def _trafilatura() -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import trafilatura                                      # noqa: WPS433 — optional dependency, loaded on use
        from trafilatura.metadata import extract_metadata       # noqa: F401
    return trafilatura


def trafilatura_available() -> bool:
    try:
        _trafilatura()
        return True
    except Exception:  # noqa: BLE001
        return False


def decode(body: bytes, charset: str = "") -> str:
    for enc in [c for c in (charset, "utf-8") if c]:
        try:
            return body.decode(enc)
        except (LookupError, UnicodeDecodeError):
            continue
    m = re.search(rb"""<meta[^>]+charset=["']?([A-Za-z0-9_\-]+)""", body[:4096], re.I)
    if m:
        try:
            return body.decode(m.group(1).decode("ascii"), errors="replace")
        except LookupError:
            pass
    return body.decode("utf-8", errors="replace")


def sniff_kind(body: bytes, content_type: str, url: str) -> str:
    ct = (content_type or "").lower()
    path = urlsplit(url).path.lower()
    head = body[:512].lstrip().lower()
    if body[:5] == b"%PDF-" or "pdf" in ct:
        return "pdf"
    if "html" in ct or "xml" in ct and head.startswith((b"<!doctype html", b"<html")) or \
            head.startswith((b"<!doctype html", b"<html")) or (not ct and path.endswith((".html", ".htm"))):
        return "html"
    if "json" in ct or path.endswith(".json"):
        return "json"
    if ct.startswith("text/") or ct in ("application/xml", "application/rss+xml", "application/atom+xml",
                                       "application/javascript", "application/x-yaml", ""):
        if b"\x00" in body[:2048]:
            return "binary"
        return "text"
    return "binary"


_CHALLENGE_MARKERS = (
    ("cf-chl", "Cloudflare challenge"), ("challenge-platform", "Cloudflare challenge"),
    ("just a moment...", "Cloudflare interstitial"), ("attention required! | cloudflare", "Cloudflare block page"),
    ("g-recaptcha", "reCAPTCHA"), ("h-captcha", "hCaptcha"), ("hcaptcha.com", "hCaptcha"),
    ("cf-turnstile", "Cloudflare Turnstile"), ("captcha-delivery.com", "DataDome challenge"),
    ("px-captcha", "PerimeterX challenge"), ("verify you are human", "human-verification page"),
    ("are you a robot", "human-verification page"), ("unusual traffic from your computer", "unusual-traffic block"),
    ("bot detection", "bot-detection page"), ("ddos-guard", "DDoS-Guard challenge"),
    ("anomaly-modal", "anomaly challenge"), ("please enable js and disable any ad blocker", "DataDome challenge"),
)


def challenge_of(html_lower: str, status: int, text_len: int) -> str:
    """Why a page looks like a bot challenge / human-verification interstitial, or ''. Such pages are reported as
    they are and never solved, bypassed or retried around."""
    hits = [label for marker, label in _CHALLENGE_MARKERS if marker in html_lower]
    if not hits:
        return ""
    if status in (403, 429, 503) or text_len < 1500:
        return hits[0]
    return ""


def links_of(html: str, base_url: str, limit: int = MAX_LINKS) -> List[Dict[str, str]]:
    """Absolute http(s) links of a page with their anchor text, in document order, de-duplicated (fragments
    dropped)."""
    from bs4 import BeautifulSoup
    out: List[Dict[str, str]] = []
    seen = set()
    try:
        soup = BeautifulSoup(html, "html.parser")
    except Exception:  # noqa: BLE001
        return out
    base = base_url
    b = soup.find("base", href=True)
    if b is not None:
        base = urljoin(base_url, str(b.get("href")))
    self_url = urlunsplit(urlsplit(base_url)._replace(fragment=""))
    for a in soup.find_all("a", href=True):
        href = str(a.get("href") or "").strip()
        if not href or href.startswith(("javascript:", "mailto:", "tel:", "data:", "#")):
            continue
        try:
            u = urlsplit(urljoin(base, href))
        except ValueError:
            continue
        if u.scheme not in ("http", "https") or not u.netloc:
            continue
        url = urlunsplit(u._replace(fragment=""))
        if url in seen or url == self_url:
            continue
        seen.add(url)
        text = re.sub(r"\s+", " ", a.get_text(" ", strip=True))[:120]
        out.append({"url": url[:1024], "text": text})
        if len(out) >= limit:
            break
    return out


def _body_text(html: str) -> str:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    for t in soup(["script", "style", "noscript", "template", "svg", "head"]):
        t.decompose()
    return re.sub(r"\n\s*\n+", "\n\n", soup.get_text("\n", strip=True))


def _title(html: str) -> str:
    m = re.search(r"<title[^>]*>(.*?)</title>", html[:200_000], re.I | re.S)
    if not m:
        return ""
    import html as _h
    return re.sub(r"\s+", " ", _h.unescape(m.group(1))).strip()[:300]


_SHELL_IDS = re.compile(r"""<(div|main)[^>]+id=["'](root|app|__next|__nuxt|svelte|ember-application|main-app)["']""", re.I)
_NEEDS_JS_TEXT = re.compile(r"(enable|requires?|turn on)\s+javascript|javascript (is )?(required|disabled)", re.I)


def looks_js_shell(html: str, text: str) -> bool:
    """Little extracted text from an HTML document that is mostly scripts or an application root: a page that
    renders its content with JavaScript."""
    if len(text) >= 600:
        return False
    scripts = len(re.findall(r"<script\b", html[:400_000], re.I))
    return bool(_SHELL_IDS.search(html[:400_000]) or _NEEDS_JS_TEXT.search(html[:400_000]) or
                (scripts >= 4 and len(text) < 300))


def extract_html(html: str, url: str, *, status: int = 200) -> Extracted:
    out = Extracted(kind="html")
    text: Optional[str] = None
    try:
        tf = _trafilatura()
        from trafilatura.metadata import extract_metadata
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            text = tf.extract(html, url=url, output_format="markdown", include_tables=True, include_links=False,
                              include_images=False, include_comments=False, favor_recall=True, deduplicate=False,
                              with_metadata=False)
            md = extract_metadata(html, default_url=url)
        meta = md.as_dict() if md is not None else {}
        out.metadata = {k: (v if isinstance(v, (str, int, float)) else ", ".join(map(str, v)) if isinstance(v, list)
                            else str(v))
                        for k, v in meta.items() if k in ("title", "author", "date", "sitename", "description",
                                                          "hostname", "categories", "tags", "language", "license")
                        and v not in (None, "", [])}
        out.title = str(meta.get("title") or "")[:300]
        out.extractor = "trafilatura"
    except ImportError:
        out.note = "trafilatura is not installed; the visible body text is used"
    except Exception as e:  # noqa: BLE001 — a page the extractor cannot parse is still read as text below
        out.note = f"trafilatura failed ({type(e).__name__}); the visible body text is used"
    body_text = ""
    if not text or len(text.strip()) < 200:
        try:
            body_text = _body_text(html)
        except Exception:  # noqa: BLE001
            body_text = ""
        if len(body_text.strip()) > len((text or "").strip()):
            text, out.extractor = body_text, "body_text"
    out.text = convert_base64_images_to_links((text or "").strip())
    out.title = out.title or _title(html)
    out.links = links_of(html, url)
    low = html[:300_000].lower()
    out.challenge = challenge_of(low, status, len(out.text))
    out.needs_js = not out.challenge and looks_js_shell(html, out.text)
    return out


def extract(body: bytes, *, content_type: str, charset: str, url: str, status: int = 200) -> Extracted:
    kind = sniff_kind(body, content_type, url)
    if kind == "html":
        return extract_html(decode(body, charset), url, status=status)
    if kind == "pdf":
        out = Extracted(kind="pdf", extractor="pypdf")
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(body))
            out.metadata["pages"] = len(reader.pages)
            info = reader.metadata or {}
            out.title = str(info.get("/Title") or "")[:300]
            out.text = "\n\n".join((p.extract_text() or "").strip() for p in reader.pages)
        except ImportError:
            out.note = "pypdf is not installed: the PDF was not read"
        except Exception as e:  # noqa: BLE001 — a malformed or truncated document is an observation
            out.note = f"the PDF could not be read ({type(e).__name__})"
        return out
    if kind == "json":
        txt = decode(body, charset)
        try:
            txt = json.dumps(json.loads(txt), indent=1, ensure_ascii=False)
        except ValueError:
            pass
        return Extracted(kind="json", extractor="passthrough", text=txt)
    if kind == "text":
        txt = decode(body, charset)
        b = binary_payload_kind(txt)
        if b:
            return Extracted(kind="binary", note=f"binary content ({b}), not a page")
        return Extracted(kind="text", extractor="passthrough", text=convert_base64_images_to_links(txt))
    return Extracted(kind="binary", note=f"binary content ({identify_binary_bytes(body[:64])}, "
                                         f"{content_type or 'no content type'}), not extracted")


def bounded(text: str) -> str:
    """The stored text, capped like Hermes's stored copy."""
    if len(text) > MAX_STORED_TEXT_CHARS:
        return text[:MAX_STORED_TEXT_CHARS] + (f"\n\n[... stored copy truncated at {MAX_STORED_TEXT_CHARS:,} chars of "
                                               f"{len(text):,} ...]")
    return text

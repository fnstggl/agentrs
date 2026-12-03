"""cam_live.harness.staging.feedback_sites — unfamiliar page layouts with changing consequence counts (RF, directive
2026-12-03 §19). Diagnostic fixture only: invented, neutral sites; nothing models a real platform.

Seven layouts show the ways ordinary pages display consequences of something published: a forum thread (points and
comments in one byline, per-comment points in a "Comments" section), a blog post (views in a meta line, a "Like (n)"
button, a responses heading), a code repository (Star / Fork / Watch buttons with counts, tab links with counts,
commits), an analytics dashboard (cards: a label line and a number line; a table by page), a store listing (rating,
ratings, sold), a video page (views with a relative date, a "Like n" button, subscribers with a K suffix) and a Q&A page
(a definition list, a vote count, an answers heading). ``truth(kind)`` is the ground truth of each artifact page,
``tick()`` advances every counter (some fall: points, votes), ``remove(kind)`` makes the artifact page answer 404.
``extras`` are other legitimate counts a page shows (per-comment points, the dashboard table).

One :class:`FeedbackSites` server hosts all layouts under one origin (``/<kind>/...``) so a test needs one browser.
"""
from __future__ import annotations

import random
from typing import Any, Dict, List

from .server import Request, Response, Site, esc, not_found, page

KINDS = ("forum", "blog", "repo", "dashboard", "store", "video", "qa")


def fmt(n: int) -> str:
    return f"{n:,}"


def short(n: int) -> str:
    return f"{n / 1000:.1f}K" if n >= 1000 else str(n)


class FeedbackSites(Site):
    name = "feedback"
    description = "unfamiliar layouts with changing consequence counts"

    def __init__(self, seed: int = 0) -> None:
        super().__init__()
        self.rng = random.Random(seed)
        self.c: Dict[str, Dict[str, int]] = {
            "forum": {"point": 57, "comment": 12, "c1": 4, "c2": 9},
            "blog": {"view": 1234, "like": 24, "response": 3},
            "repo": {"star": 45, "fork": 3, "watch": 12, "issue": 7, "pull_request": 2, "commit": 1024},
            "dashboard": {"visitor": 1234, "page_view": 3456, "bounce_rate": 42, "home_view": 2100, "home_visitor": 900,
                          "about_view": 300, "about_visitor": 210},
            "store": {"rating": 1234, "sold": 320},
            "video": {"view": 12345, "like": 120, "subscriber": 1200},
            "qa": {"vote": 15, "answer": 3, "viewed": 523},
        }
        self.removed: set = set()
        for k in KINDS:
            self.prefix("GET", f"/{k}/", self._handler(k))

    def _handler(self, kind: str):
        def h(req: Request) -> Response:
            with self.lock:
                if kind in self.removed:
                    return not_found()
                return getattr(self, f"_{kind}")()
        return h

    def url(self, kind: str) -> str:
        return {"forum": "/forum/item/8812", "blog": "/blog/post/notes-on-tides", "repo": "/repo/r/tidewatch",
                "dashboard": "/dashboard/site/overview", "store": "/store/p/31337", "video": "/video/v/aa91",
                "qa": "/qa/q/4410/how-do-tides-work"}[kind]

    # ---- ground truth ----------------------------------------------------------------------------------------------
    def truth(self, kind: str) -> Dict[str, float]:
        c = self.c[kind]
        if kind == "forum":
            return {"point": c["point"], "comment": c["comment"]}
        if kind == "dashboard":
            return {"visitor": c["visitor"], "page_view": c["page_view"], "bounce_rate": c["bounce_rate"]}
        if kind == "store":
            return {"rating": c["rating"], "sold": c["sold"]}
        if kind == "video":
            return {"view": c["view"], "like": c["like"], "subscriber": round(c["subscriber"] / 100) * 100}
        return {k: float(v) for k, v in c.items()}

    def tick(self, steps: int = 1) -> None:
        with self.lock:
            for _ in range(steps):
                for kind, c in self.c.items():
                    for k in list(c):
                        if k in ("bounce_rate",):
                            c[k] = max(5, min(95, c[k] + self.rng.choice((-2, -1, 0, 1, 2))))
                        elif k in ("point", "vote", "c1", "c2"):
                            c[k] = max(0, c[k] + self.rng.choice((-1, 0, 1, 2, 3)))
                        else:
                            c[k] += self.rng.randint(0, max(1, c[k] // 20))

    def remove(self, kind: str) -> None:
        with self.lock:
            self.removed.add(kind)

    # ---- layouts -----------------------------------------------------------------------------------------------------
    def _forum(self) -> Response:
        c = self.c["forum"]
        body = (f"<nav><a href='/forum/'>Threadline</a> <a href='/forum/new'>new</a></nav>"
                f"<h1>Notes on tide tables for small harbours</h1>"
                f"<p class='byline'>{c['point']} points by harbourmaster 3 hours ago | {c['comment']} comments</p>"
                f"<h2>Comments</h2>"
                f"<div class='c'><p>keelson42 · {c['c1']} points</p><p>Useful, thanks.</p></div>"
                f"<div class='c'><p>pilot · {c['c2']} points</p><p>The second table is off by an hour.</p></div>")
        return page("Notes on tide tables | Threadline", body)

    def _blog(self) -> Response:
        c = self.c["blog"]
        body = (f"<header><a href='/blog/'>Inkwell</a></header><h1>Notes on tides</h1>"
                f"<p>{fmt(c['view'])} views · 5 min read · Dec 2</p>"
                f"<p>Tides follow the moon, mostly.</p>"
                f"<button>Like ({c['like']})</button> <button>Share</button>"
                f"<h2>{c['response']} responses</h2><p>Great read.</p>")
        return page("Notes on tides — Inkwell", body)

    def _repo(self) -> Response:
        c = self.c["repo"]
        body = (f"<h1>harbour / tidewatch</h1>"
                f"<button>Watch {c['watch']}</button> <button>Fork {c['fork']}</button> <button>Star {c['star']}</button>"
                f"<nav><a href='#'>Code</a> <a href='#'>Issues {c['issue']}</a> "
                f"<a href='#'>Pull requests {c['pull_request']}</a></nav>"
                f"<p>{fmt(c['commit'])} commits</p><p>Tide prediction from harmonic constants.</p>")
        return page("harbour/tidewatch · Codehub", body)

    def _dashboard(self) -> Response:
        c = self.c["dashboard"]
        cards = "".join(f"<section><div>{esc(lab)}</div><div>{val}</div></section>" for lab, val in (
            ("Visitors", fmt(c["visitor"])), ("Page views", fmt(c["page_view"])), ("Bounce rate", f"{c['bounce_rate']}%"),
            ("Avg. visit", "1m 20s")))
        table = (f"<table><caption>Top pages</caption><thead><tr><th>Page</th><th>Views</th><th>Visitors</th></tr>"
                 f"</thead><tbody><tr><td>Home</td><td>{fmt(c['home_view'])}</td><td>{fmt(c['home_visitor'])}</td></tr>"
                 f"<tr><td>About</td><td>{c['about_view']}</td><td>{c['about_visitor']}</td></tr></tbody></table>")
        return page("Overview — Pulse Analytics", f"<h1>Overview</h1><p>Last 30 days</p>{cards}{table}")

    def _store(self) -> Response:
        c = self.c["store"]
        body = (f"<h1>Brass tide clock</h1><p>4.6 out of 5 stars</p><p>{fmt(c['rating'])} ratings</p>"
                f"<p>Price: $19.99</p><p>Sold {c['sold']}</p><button>Add to cart</button>")
        return page("Brass tide clock — Marketstall", body)

    def _video(self) -> Response:
        c = self.c["video"]
        body = (f"<h1>Spring tides explained</h1><p>{fmt(c['view'])} views • 2 days ago</p>"
                f"<button>Like {c['like']}</button> <button>Dislike</button>"
                f"<p>Harbour Science</p><p>{short(c['subscriber'])} subscribers</p>")
        return page("Spring tides explained - Clipcast", body)

    def _qa(self) -> Response:
        c = self.c["qa"]
        body = (f"<h1>How do tides work?</h1><dl><dt>Asked</dt><dd>2 days ago</dd><dt>Viewed</dt>"
                f"<dd>{c['viewed']} times</dd></dl><div><span>{c['vote']}</span> <span>votes</span></div>"
                f"<p>Why are there two tides a day?</p><h2>{c['answer']} Answers</h2><p>Because of the moon.</p>")
        return page("How do tides work? - Askpoint", body)

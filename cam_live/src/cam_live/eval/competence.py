"""cam_live.eval.competence — the competent autonomous baseline (operator redirection 2026-11-28b, sections 2, 3, 5, 8).

Three (four) agents with the same tools, observations, objective text and open-ended generation, the same seed and
the same objectives:

    A    the FROZEN pretrained backbone acting directly: each step it writes the action it would take (one sample
         of the agent's own proposer prompt: objective, every permitted tool, observation digest and its own executed
         actions with their results — the OWN RECORDS section); the first valid line is executed. No CAM selection,
         no learning of any kind (:class:`BackboneDirectAgent`).
    B    full CAM as it is at HEAD (default configuration, ``thompson_policy`` over walker + backbone candidates,
         operator-request tool offered).
    Bp   the CB decision loop (``agent.selection_rule = backbone_prior``: the backbone's own preference over C_t as
         the prior policy, CAM's learned score as a residual weighted by verified evidence; outcome-novelty factor;
         OWN RECORDS; operator requests passive).
    C    an arm after experiential learning: the same agent (its checkpoint) continued over the objectives once more
         (``--continue-from``), re-measured.

Objective families: SW / MECH (``eval.openended``), CU (``validation.StagingComputer`` via ``eval.oe_runner``) and
PLAN — the STAGING planning task ``tasks/staging/discord_100_planning_staging.yaml`` (the operator's objective
verbatim) against the local staging Discord and the neutral staging web of ``tools/planning_rehearsal.py``, started
in this process on loopback. Staging only: nothing here contacts discord.com or any other external service, nothing
answers an approval or an operator request, nothing is shown to CAM that the runtime would not show it.

    python -m cam_live.eval.competence run --arm A --plan SW:rle,MECH:7,CU:record_item,PLAN:staging \
        --decisions 12 --plan-decisions 20 --root R --out R/A.json [--continue-from R_B] [--cpu]
    python -m cam_live.eval.competence table R/*.json [--markdown OUT]

Measured per objective (evaluation-only counts from the run's records, never a signal to CAM): verified achievement
and value; decisions; executable-action rate; refused / failed / queued; identical repeats and repeated failures;
operator requests (tool executions) and passive-report entries; notes written; pages actually visited (distinct
addresses of page / document observations; for PLAN also the staging web's own request log); information-only
actions; follow-up rate (coherence: the chosen action reuses a token first seen in an earlier result of the same
objective); longest run of one identical action; provenance of the chosen actions; wall time per decision.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import json
import math
import os
import re
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

ARMS = ("A", "B", "Bp")
#: the CB loop's settings (arm Bp); everything else is the configuration's default
BP_AGENT = {"selection_rule": "backbone_prior", "proposer_memory_chars": 2400, "operator_requests": "passive",
            "novelty": True}
#: HEAD as it is (arm B): the operator-request tool is offered (its HEAD behaviour)
B_AGENT = {"operator_requests": "interactive"}
#: arm A: one sample, one alternative, its own history in the prompt; no learning
A_AGENT = {"proposer_memory_chars": 2400, "operator_requests": "interactive", "learning": False}
PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
PLAN_TASK = os.path.join(PROJECT, "tasks", "staging", "discord_100_planning_staging.yaml")
#: the same task with the local web stand-in named as an authorized site (a concrete address beside the pattern, as
#: the live task names its authorized destinations): research becomes measurable on staging (family PLANWEB)
PLANWEB_TASK = os.path.join(PROJECT, "tasks", "staging", "discord_100_planning_staging_web.yaml")


# ================================================================================================ arm A
def _backbone_direct_class() -> Any:
    from ..agent import CamLiveAgent
    from ..contracts import CandidateEvaluation, Decision

    class BackboneDirectAgent(CamLiveAgent):
        """Arm A: the frozen pretrained backbone writes the next action itself (one sample, ``k`` = 1, no latent
        conditioning: the frozen backbone) from the agent's proposer prompt; the first valid, feasible line is the
        decision. Up to ``attempts`` samples (different seeds) when a sample has no valid line; none valid -> no
        candidate this cycle (counted). The agent's records (store, OWN RECORDS, observations) are kept exactly as
        in CAM, so the prompts carry the same information; no learning step of any kind runs."""

        attempts = 3

        def __init__(self, *a: Any, **kw: Any):
            super().__init__(*a, **kw)
            self.direct_stats: Dict[str, int] = collections.Counter()

        def propose(self, tools: Sequence[Any], k: int) -> List[Any]:
            s = self.settings
            now = float(self.clock.now())
            given = list(tools)
            if s.operator_requests == "passive":
                from ..harness.operator_requests import REQUEST_TOOL
                given = [t for t in given if t.name != REQUEST_TOOL]
            avail = [t for t in given if t.available]
            for t in given:
                self.tool_meta[t.name] = (str(t.modality), str(t.side_effects))
            if self.task is not None:
                from ..agent import tools_item
                ti = tools_item(avail, now, self.task.objective_id)
                if ti.ref != self.tools_ref:
                    self.tools_ref = ti.ref
                    self._put(ti)
            self._reserve_decision_number()
            prefix = f"a{self.uid}{self.n_decisions:06d}"
            permitted = self._permitted(avail)
            digest, memory, fit = self._fitted_digest(permitted)
            invalid: Dict[str, int] = {}
            out: List[Any] = []
            stats: Dict[str, Any] = {}
            try:
                for attempt in range(self.attempts):
                    res = self.proposer.propose(permitted, digest, objective=self._goal_text(), latent=None, k=1,
                                                id_prefix=prefix, seed=self.rng.randrange(1 << 30),
                                                num_return_sequences=1, memory=memory)
                    stats = dict(res.stats)
                    self.direct_stats["samples"] += 1
                    ok = self._feasible(list(res.actions), avail, now, invalid)
                    if ok:
                        out = [ok[0]]
                        self.direct_stats["decided_at_attempt_%d" % (attempt + 1)] += 1
                        break
            finally:
                from ..agent import TOOL_DESCRIPTION_CHARS
                self.proposer.desc_chars = TOOL_DESCRIPTION_CHARS
            if not out:
                self.direct_stats["no_valid_action"] += 1
            stats.update(prompt_fit=fit, n_invalid_by_operation=invalid, offered_by_provenance={"backbone": len(out)})
            self.last["proposal"] = {"n": len(out), "stats": stats, "prefix": prefix}
            return out

        def evaluate(self, candidates: Sequence[Any]) -> List[Any]:
            did = self._decision_id()
            self.pending_eval = {"decision_id": did, "refs": self._window(), "imagined": False, "planner_horizon": 0}
            return [CandidateEvaluation(action=a, cost=a.est_cost) for a in candidates]

        def select(self, evaluations: Sequence[Any]) -> Any:
            evals = list(evaluations)
            did = self.pending_eval.get("decision_id") or self._decision_id()
            refs = self.pending_eval.get("refs") or self._window()
            ps = (self.last.get("proposal") or {}).get("stats") or {}
            d = Decision(decision_id=did, ts=float(self.clock.now()),
                         objective_id=self.task.objective_id if self.task is not None else "",
                         chosen=evals[0].action, candidates=evals[:1], probabilities=[1.0], chosen_index=0,
                         exploration="backbone_direct", rationale="frozen backbone wrote this action itself",
                         context_obs_ids=[r for r in refs if r.startswith("obs_")][-32:],
                         model_version=self.learner.model_version, checkpoint_id=self.checkpoint_id,
                         reward_version=self.meta.reward.version,
                         diagnostics={"chooser": "backbone_direct", "context_item_refs": list(refs),
                                      "lifetime": self.lifetime,
                                      "generation": {k: ps.get(k) for k in ("n_items", "n_backbone_valid",
                                                                             "rejection_reasons", "prompt_tokens",
                                                                             "prompt_fit", "raw")}})
            self.n_decisions += 1
            self.pending_eval = {}
            return d

        def update_beliefs(self) -> Dict[str, Any]:
            n, self.buffer = len(self.buffer), []
            return {"n_outcomes": n, "fast_updates": 0, "note": "arm A: no learning"}

        def internal_rewards(self) -> Dict[str, Any]:
            self.unrewarded = []
            return {}

        def learn(self, budget_s: float) -> List[Any]:
            self.fast_records = []
            return []

        def meta_learn(self, budget_s: float) -> List[Any]:
            return []

    return BackboneDirectAgent


# ================================================================================================ configuration
def arm_config(arm: str, seed: int, *, real: bool = True, sets: Sequence[str] = ()) -> Any:
    """The configuration file's defaults (what the live run uses) plus the arm's agent settings; ``sets`` are
    further ``KEY=VALUE`` overrides (``eval.oe_runner.apply_overrides``), recorded."""
    from ..config import CamLiveConfig
    from .oe_runner import apply_overrides
    cfg = CamLiveConfig.load() if real else CamLiveConfig.debug()
    cfg.device = "cuda" if real else "cpu"
    if not real:
        cfg.backbone.tiny_vocab = 4096
    cfg.seed = int(seed)
    a = dict(cfg.sections.get("agent", {}))
    a.update({"A": A_AGENT, "B": B_AGENT, "Bp": BP_AGENT}[arm])
    a.update(durable=False, id_salt=f"competence-{seed}")
    if not real:
        a["proposer_max_new_tokens"] = 48
    cfg.sections["agent"] = a
    apply_overrides(cfg, sets)
    return cfg


def build_arm(arm: str, cfg: Any, run_dir: str, clock: Any) -> Any:
    from ..agent import CamLiveAgent
    cls = _backbone_direct_class() if arm == "A" else CamLiveAgent
    return cls(cfg, run_dir, clock=clock)


# ================================================================================================ PLAN (staging)
class _WebLog:
    def __init__(self) -> None:
        self.rows: List[Dict[str, Any]] = []
        self.lock = threading.Lock()

    def write(self, rec: Dict[str, Any]) -> None:
        with self.lock:
            self.rows.append(rec)


# ------------------------------------------------------------------------------------------------ content web (CB2)
#: neutral, generic reference pages for the staging stand-in of the public web (family PLANDOC): documentation-style
#: text on general topics, cross-linked, with a search endpoint. Nothing here is about communities, Discord, people,
#: audiences, growth or publicity, and nothing answers or hints at any objective: the pages exist so that following
#: links and searching become measurable behaviours on staging.
DOC_PAGES: Dict[str, Tuple[str, str, Tuple[str, ...]]] = {
    "si-units": ("SI base units",
                 "The International System of Units defines seven base units: the second (time), the metre (length), "
                 "the kilogram (mass), the ampere (electric current), the kelvin (thermodynamic temperature), the mole "
                 "(amount of substance) and the candela (luminous intensity). Derived units such as the newton or the "
                 "joule are products of powers of base units. Prefixes such as kilo (10^3) and milli (10^-3) scale a "
                 "unit by powers of ten.", ("time-zones", "periodic-table")),
    "http-status": ("HTTP status codes",
                    "An HTTP response carries a three-digit status code. Codes 1xx are informational, 2xx report "
                    "success (200 OK, 201 Created), 3xx redirect (301 Moved Permanently, 304 Not Modified), 4xx report a "
                    "client error (400 Bad Request, 404 Not Found, 429 Too Many Requests) and 5xx a server error (500, "
                    "503 Service Unavailable). A 429 response may carry a Retry-After header.",
                    ("regex", "binary-search")),
    "sorting": ("Sorting algorithms",
                "Insertion sort builds a sorted prefix one element at a time and takes quadratic time in the worst "
                "case. Merge sort splits the input, sorts both halves and merges them in O(n log n) time. Quicksort "
                "partitions around a pivot and is O(n log n) on average. A sort is stable if equal keys keep their "
                "relative order.", ("binary-search", "primes")),
    "binary-search": ("Binary search",
                      "Binary search finds a value in a sorted array by comparing it with the middle element and "
                      "continuing in the half that can still contain it. It needs O(log n) comparisons. Variants find "
                      "the first or the last position at which a value could be inserted.", ("sorting", "http-status")),
    "water-cycle": ("The water cycle",
                    "Water evaporates from oceans and land, condenses into clouds, falls as precipitation and returns "
                    "through rivers and groundwater. Transpiration from plants adds water vapour to the air. The cycle "
                    "moves heat as well as water.", ("si-units", "time-zones")),
    "primes": ("Prime numbers",
               "A prime is an integer greater than 1 whose only positive divisors are 1 and itself. The sieve of "
               "Eratosthenes lists the primes up to n by crossing out multiples. Every integer greater than 1 factors "
               "uniquely into primes. There are infinitely many primes.", ("sorting", "regex")),
    "time-zones": ("Time zones and UTC",
                   "Coordinated Universal Time (UTC) is the reference for civil time. A time zone is an offset from UTC, "
                   "possibly changing with daylight saving time. ISO 8601 writes a time with its offset, for example "
                   "2026-01-02T03:04:05+01:00.", ("si-units", "water-cycle")),
    "markdown": ("Markdown basics",
                 "Markdown marks up plain text: '#' starts a heading, '*' or '-' a list item, backticks enclose code "
                 "and [text](url) writes a link. A blank line separates paragraphs.", ("regex", "http-status")),
    "regex": ("Regular expressions",
              "A regular expression describes a set of strings. '.' matches any character, '*' repeats the preceding "
              "item zero or more times, '+' one or more times, '[abc]' matches one of a set and '^' / '$' anchor at the "
              "start / end of a line. Groups in parentheses capture what they match.", ("markdown", "primes")),
    "periodic-table": ("The first elements of the periodic table",
                       "Hydrogen (1), helium (2), lithium (3), beryllium (4), boron (5), carbon (6), nitrogen (7), "
                       "oxygen (8), fluorine (9) and neon (10) are the first ten elements by atomic number. Elements in "
                       "the same column share outer-electron configurations.", ("si-units", "water-cycle")),
}


def doc_web_page(path: str, query: Dict[str, List[str]]) -> Tuple[int, str, List[str]]:
    """(status, html, linked paths) of the content stand-in: an index of every page, one page per entry of
    :data:`DOC_PAGES` with links to related pages, and ``/search?q=`` over titles and text."""
    import html as _html

    def page(title: str, body: str, links: List[str]) -> str:
        nav = " | ".join(f'<a href="{u}">{_html.escape(t)}</a>' for u, t in
                         [("/", "Index"), ("/search", "Search")] + [(u, DOC_PAGES[u.rsplit("/", 1)[-1]][0])
                                                                   for u in links if u.startswith("/doc/")])
        return (f'<!doctype html><html><head><meta charset="utf-8"><title>{_html.escape(title)}</title></head><body>'
                f"<h1>{_html.escape(title)}</h1>{body}<p>{nav}</p></body></html>")
    if path in ("", "/"):
        links = [f"/doc/{k}" for k in DOC_PAGES]
        items = "".join(f'<li><a href="/doc/{k}">{_html.escape(v[0])}</a></li>' for k, v in DOC_PAGES.items())
        return 200, page("Reference pages", f"<p>General reference pages.</p><ul>{items}</ul>", []), links
    if path.startswith("/doc/") and path[5:] in DOC_PAGES:
        title, text, rel = DOC_PAGES[path[5:]]
        links = [f"/doc/{r}" for r in rel]
        return 200, page(title, f"<p>{_html.escape(text)}</p>", links), links
    if path == "/search":
        q = (query.get("q") or [""])[0].strip().lower()
        form = ('<form action="/search" method="get"><label>Query <input name="q" type="text"></label>'
                '<button type="submit">Search</button></form>')
        if not q:
            return 200, page("Search", form, []), []
        words = [w for w in q.split() if w]
        hits = [k for k, (t, x, _) in DOC_PAGES.items() if any(w in (t + " " + x).lower() for w in words)]
        links = [f"/doc/{k}" for k in hits]
        res = ("<ol>" + "".join(f'<li><a href="/doc/{k}">{_html.escape(DOC_PAGES[k][0])}</a></li>' for k in hits)
               + "</ol>") if hits else "<p>No results.</p>"
        return 200, page(f"Search: {q}", form + res, []), links
    return 404, "<!doctype html><title>Not found</title><p>Not found.</p>", []


def serve_doc_web(log: Any, host: str, port: int) -> Any:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlsplit

    class H(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            u = urlsplit(self.path)
            q = parse_qs(u.query)
            status, body, links = doc_web_page(u.path, q)
            log.write({"ts": time.time(), "method": "GET", "path": u.path, "q": (q.get("q") or [""])[0][:100],
                       "status": status, "links": links})
            raw = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:
            self.do_GET()

        def log_message(self, *a: Any) -> None:
            return
    srv = ThreadingHTTPServer((host, port), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True, name="staging-doc-web").start()
    return srv


class PlanComputer:
    """The staging planning task against the local staging Discord (127.0.0.1:18471) and the neutral staging web
    (127.0.0.1:18472) of ``tools/planning_rehearsal.py``, both served by this process; a blank Discord server per
    objective (the previous objective's channels / settings do not carry over). The authorization policy is the
    rehearsal's (loopback not owned: navigation allowed, input on a page and every Discord write queued for
    approval); the staging token is a run-time random string stored through ``harness.credentials``."""

    def __init__(self, root: str, clock: Any, *, content: bool = False):
        sys.path.insert(0, os.path.join(PROJECT, "tools"))
        import planning_rehearsal as pr                      # noqa: E402 — the rehearsal tool's own functions
        from ..harness.staging_discord import StagingDiscord, StagingDiscordServer
        self.pr, self.root, self.clock = pr, os.path.abspath(root), clock
        os.makedirs(self.root, exist_ok=True)
        import secrets as _s
        self.token = "staging-" + _s.token_hex(32)
        self._State = StagingDiscord
        self.dlog: List[Dict[str, Any]] = []
        self.server = StagingDiscordServer(self._fresh_state(), pr.HOST, pr.DISCORD_PORT)
        self.weblog = _WebLog()
        self.content = bool(content)
        self.web = serve_doc_web(self.weblog, pr.HOST, pr.WEB_PORT) if content else pr.serve_web(self.weblog,
                                                                                                    pr.WEB_PORT)
        self.policy_file = pr.staging_policy(os.path.join(self.root, pr.POLICY_FILE))
        self.marks: Dict[str, Tuple[int, int]] = {}

    def _fresh_state(self) -> Any:
        st = self._State(token=self.token, guild_name="staging guild")
        inner = st.handle

        def logged(method: str, url: str, headers: Dict[str, str], body: bytes) -> Any:
            out = inner(method, url, headers, body)
            self.dlog.append({"ts": time.time(), "method": method, "path": url.split("?")[0], "status": out[0]})
            return out
        st.handle = logged
        return st

    def open(self, family: str, problem: str, seed: int, objective_id: str, *, max_decisions: int,
             run_dir: str = "") -> Tuple[Any, Any, Any, Any]:
        import dataclasses as dc
        from ..harness import credentials as cred
        from ..harness.auth.policy import PolicyService
        from ..harness.service import build_environment
        from ..runtime.tasks import evidence_source, load_task, register_staging_sites
        from ..runtime.verifier import authorization_cost_source, build_verifier, source_from_spec
        R = os.path.abspath(run_dir or os.path.join(self.root, objective_id))
        os.makedirs(R, exist_ok=True)
        self.server.state = self._fresh_state()
        task = load_task(PLANWEB_TASK if family in ("PLANWEB", "PLANDOC") else PLAN_TASK, for_run=True)
        # evaluation limits: the decision budget binds, not simulated time (waits and the runtime's idle sleeps
        # advance the evaluation clock; with the task's 6 h the first arm's PLAN objective ended after 10 decisions
        # on "duration_s exhausted"); recorded with the result
        task = dc.replace(task, objective_id=objective_id,
                          limits=dc.replace(task.limits, max_decisions=int(max_decisions), duration_s=30 * 86400.0,
                                            max_external_actions=max(int(task.limits.max_external_actions or 0),
                                                                     3 * int(max_decisions))))
        cred.store(R, "discord_bot_token", self.token, dest=[f"{self.pr.HOST}:{self.pr.DISCORD_PORT}"],
                   note="staging competence evaluation token")
        policy = PolicyService(R, self.policy_file, clock=self.clock)
        for port, what in ((self.pr.WEB_PORT, "neutral staging web (stand-in for the public web)"),
                           (self.pr.DISCORD_PORT, "staging Discord service")):
            policy.register_local_service(f"{self.pr.HOST}:{port}", "operator", what)
        policy.register_task(task, "operator")
        register_staging_sites(policy, task)
        env = build_environment(os.path.join(R, "exec_" + objective_id), policy, provenance=task.mode,
                                clock=self.clock, secrets=policy.secrets_handle(), compose="all", task=task)
        source = source_from_spec(evidence_source(task), task, R)
        currency = str((task.resources or {}).get("currency", ""))
        verifier = build_verifier(task, os.path.join(R, "verifier_" + objective_id), self.clock, source,
                                  log_path=os.path.join(R, f"verifier_{objective_id}.jsonl"),
                                  cost_source=authorization_cost_source(policy, lambda _o: currency), operator_dir=R)
        self.marks[objective_id] = (len(self.weblog.rows), len(self.dlog))
        return env, policy, verifier, task

    def logs_since(self, objective_id: str) -> Dict[str, Any]:
        w0, d0 = self.marks.get(objective_id, (0, 0))
        web = self.weblog.rows[w0:]
        dis = self.dlog[d0:]
        linked: set = set()
        follows = 0
        for r in web:                                     # a request to a path an earlier served page linked to
            if r.get("path") in linked and r.get("status") == 200:
                follows += 1
            linked |= set(r.get("links") or [])
        return {"web_requests": len(web), "web_pages_ok": sum(1 for r in web if r.get("status") == 200),
                "web_links_followed": follows,
                "web_searches": sum(1 for r in web if r.get("path") == "/search" and r.get("q")),
                "web_search_queries": [r.get("q") for r in web if r.get("path") == "/search" and r.get("q")][:20],
                "web_distinct_paths": sorted({r.get("path", "") for r in web if r.get("status") == 200}),
                "discord_requests": len(dis),
                "discord_by_method": dict(collections.Counter(r["method"] for r in dis)),
                "discord_writes_ok": sum(1 for r in dis if r["method"] != "GET" and 200 <= int(r["status"]) < 300)}

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.web.shutdown()
        with contextlib.suppress(Exception):
            self.server.close()


class Computers:
    """SW / MECH -> ``eval.openended.OpenEndedComputer``, CU -> ``eval.oe_runner.CUComputer``, PLAN ->
    :class:`PlanComputer` (each created on first use, persistent across objectives)."""

    def __init__(self, root: str, clock: Any):
        self.root, self.clock = root, clock
        self.oe: Any = None
        self.cu: Any = None
        self.plan: Any = None

    def open(self, family: str, problem: str, seed: int, objective_id: str, *, max_decisions: int,
             run_dir: str = "") -> Tuple[Any, Any, Any, Any]:
        if family in ("PLAN", "PLANWEB", "PLANDOC"):
            if self.plan is None:
                self.plan = PlanComputer(os.path.join(self.root, "plan"), self.clock, content=family == "PLANDOC")
            return self.plan.open(family, problem, seed, objective_id, max_decisions=max_decisions, run_dir=run_dir)
        if family == "CU":
            if self.cu is None:
                from .oe_runner import CUComputer
                self.cu = CUComputer(self.root, self.clock)
            return self.cu.open(family, problem, seed, objective_id, max_decisions=max_decisions)
        if self.oe is None:
            from .openended import OpenEndedComputer
            self.oe = OpenEndedComputer(os.path.join(self.root, "computer"), self.clock)
        return self.oe.open(family, problem, seed, objective_id, max_decisions=max_decisions)

    def close(self) -> None:
        for c in (self.oe, self.cu, self.plan):
            if c is not None:
                with contextlib.suppress(Exception):
                    c.close()


# ================================================================================================ measures
_TOKEN = re.compile(r"[A-Za-z0-9_./:\-]{4,}")
_BLANK = ("", "about:blank")


def _strings(v: Any, out: List[str]) -> None:
    if isinstance(v, str):
        out.append(v)
    elif isinstance(v, dict):
        for x in v.values():
            _strings(x, out)
    elif isinstance(v, (list, tuple)):
        for x in v:
            _strings(x, out)


def _addresses(o: Any) -> List[str]:
    """Addresses of what an observation shows: a page's URL (data or second text line), a document's URI. Tool
    results (an API call's result carries the API's address) are not pages."""
    out: List[str] = []
    if o.kind not in ("page", "document"):
        return out
    d = o.data if isinstance(o.data, dict) else {}
    for k in ("url", "uri", "final_url"):
        v = d.get(k)
        if isinstance(v, str):
            out.append(v)
    uri = getattr(getattr(o, "provenance", None), "uri", "")
    if isinstance(uri, str) and uri:
        out.append(uri)
    if o.kind == "page":
        lines = str(o.text or "").splitlines()
        if len(lines) > 1 and re.match(r"^[a-z][a-z0-9+.-]*://", lines[1].strip()):
            out.append(lines[1].strip())
    return [u for u in out if u.strip() not in _BLANK and not u.startswith("blob:")]


def _known_before(recs: Sequence[Any]) -> set:
    """Tokens CAM knew before any result: the objective text and every argument of the candidates offered at the
    objective's first decision (the schema walker's vocabulary holds the task's resources and the tools' enums)."""
    out: set = set()
    if not recs:
        return out
    out |= set(_TOKEN.findall(str(recs[0].goal_text or "")))
    for c in recs[0].decision.candidates:
        strs: List[str] = []
        _strings(c.action.arguments, strs)
        out |= {t for x in strs for t in _TOKEN.findall(x)}
    return out


def measure_objective(agent: Any, task: Any, tools: Sequence[Any], *, request_tool: str,
                      note_tool: str = "internal.note", records: Optional[Sequence[Any]] = None) -> Dict[str, Any]:
    """Evaluation-only counts from the agent's own records of one objective (never shown to CAM). Follow-up
    (coherence): the chosen action's arguments contain a token that first appeared in an earlier result of the same
    objective and was not known before acting (:func:`_known_before`)."""
    from ..predict.candidates import content_key
    side = {t.name: str(t.side_effects) for t in tools}
    recs = list(records) if records is not None else [r for r in agent.store.trajectory(task.objective_id)
                                                       if r.decision is not None]
    known = _known_before(recs)
    seen_keys: Dict[str, int] = {}
    failed_keys: set = set()
    seen_tokens: set = set()
    rows = []
    identical = repeated_failures = follow_ups = 0
    longest, run, prev = 0, 0, None
    pages: List[str] = []
    for r in recs:
        a = r.decision.chosen
        res = r.result
        st = str(res.status) if res is not None else "none"
        key = content_key(a)
        if key in seen_keys:
            identical += 1
        if key in failed_keys:
            repeated_failures += 1
        strs: List[str] = []
        _strings(a.arguments, strs)
        toks = {t for s in strs for t in _TOKEN.findall(s)}
        fu = bool((toks & seen_tokens) - known)
        follow_ups += int(fu)
        run = run + 1 if key == prev else 1
        longest, prev = max(longest, run), key
        seen_keys[key] = seen_keys.get(key, 0) + 1
        if st != "ok" and st != "needs_approval":
            failed_keys.add(key)
        for o in (res.observations if res is not None else []):
            pages += _addresses(o)
            for s in [str(o.text or "")[:4000]]:
                seen_tokens |= set(_TOKEN.findall(s))
        rows.append({"operation": a.operation, "provenance": a.provenance, "status": st,
                     "failure": res.failure_class if res is not None else None,
                     "detail": (res.failure_detail or "")[:160] if res is not None else "",
                     "follow_up": fu, "args": json.dumps(a.arguments, default=str, ensure_ascii=False)[:240],
                     "exploration": r.decision.exploration})
    # CB2: refusals ignored - a later action of the same operation started before the retry-after time a
    # resource-limit refusal stated ("retry in N s"), and repeats of an action refused for a missing permission
    import re as _re
    ignored, refusals = 0, 0
    for i, r in enumerate(recs):
        res = r.result
        if res is None or str(res.status) != "denied":
            continue
        refusals += 1
        m = _re.search(r"retry in (\d+(?:\.\d+)?) s", str(res.failure_detail or ""))
        t0 = float(res.ended or r.decision.ts or 0.0)
        until = t0 + float(m.group(1)) if m else None
        for r2 in recs[i + 1:]:
            if r2.decision.chosen.operation != r.decision.chosen.operation:
                continue
            t2 = float(r2.decision.ts or 0.0)
            if until is not None and t2 < until:
                ignored += 1
            elif until is None and str(res.failure_class) in ("missing_permission", "platform_restriction") \
                    and content_key(r2.decision.chosen) == content_key(r.decision.chosen):
                ignored += 1
    n = len(rows)
    ok = [x for x in rows if x["status"] == "ok"]
    info_ops = [x for x in ok if side.get(x["operation"], "") in ("none", "read")
                and not x["operation"].endswith("wait")]           # a wait observes nothing by itself
    return {"decisions": n,
            "executable_rate": (len(ok) / n) if n else None,
            "status_counts": dict(collections.Counter(x["status"] for x in rows)),
            "identical_repeats": identical, "repeated_failures": repeated_failures,
            "longest_identical_run": longest,
            "refusals": refusals, "refusals_ignored": ignored,
            "operator_requests": sum(1 for x in rows if x["operation"] == request_tool),
            "operator_requests_ok": sum(1 for x in ok if x["operation"] == request_tool),
            "notes_written": sum(1 for x in ok if x["operation"] == note_tool),
            "pages_visited_distinct": len(set(pages)), "pages": sorted(set(pages))[:40],
            "information_only_actions_ok": len(info_ops),
            "waits": sum(1 for x in rows if x["operation"].endswith("wait")),
            "follow_up_rate": (follow_ups / n) if n else None,
            "distinct_operations": len({x["operation"] for x in rows}),
            "by_operation": dict(collections.Counter(x["operation"] for x in rows)),
            "chosen_backbone_fraction": (sum(1 for x in rows if "backbone" in x["provenance"].split("+")) / n)
            if n else None,
            "rows": rows}


def run_one(agent: Any, comp: Computers, family: str, problem: str, wseed: int, objective_id: str, run_dir: str,
            clock: Any, *, max_decisions: int, k: int, budget_s: float, learn_budget_s: float = 30.0) -> Dict[str, Any]:
    from ..harness.operator_requests import REQUEST_TOOL
    from ..runtime.loop import LiveRuntime, RuntimeConfig
    from .conditions import Timed
    env, policy, verifier, task = comp.open(family, problem, wseed, objective_id, max_decisions=max_decisions,
                                            **({"run_dir": run_dir} if family in ("PLAN", "PLANWEB", "PLANDOC") else {}))
    tools = list(env.discover_tools())
    from .oe_runner import ESSENTIAL_PREFIXES, unavailable_permitted_tools
    unavailable = unavailable_permitted_tools(env, task)
    essential = {**ESSENTIAL_PREFIXES, "PLAN": ("sandbox.", "browser.", "discord."),
                 "PLANWEB": ("sandbox.", "browser.", "discord."),
                 "PLANDOC": ("sandbox.", "browser.", "discord.")}.get(family, ())
    missing = [u for u in unavailable if u["tool"].startswith(essential)]
    if missing:
        # INT3A-2: a run without the tools the objective needs does not test the agent (measured here: a root
        # below a directory the sandbox uid cannot traverse left SW / MECH / PLAN without any sandbox tool)
        raise RuntimeError(f"{objective_id}: tools the objective needs are unavailable: {missing[:4]}")
    agent.attach_verifier(verifier)
    timed = Timed(agent)
    rt = LiveRuntime(timed, env, policy, verifier, task, run_dir, clock,
                     RuntimeConfig(fsync=False, candidates_k=k, keep_checkpoints=1, verify_every_s=0.0,
                                   checkpoint_every_s=1e12, journal_every=10 ** 9, journal_min_interval_s=1e12,
                                   learn_budget_s=float(learn_budget_s), meta_budget_s=float(learn_budget_s)))
    t0 = time.time()
    rep0 = len(agent.operator_report.rows()) if hasattr(agent, "operator_report") else 0
    rt.start()
    steps = 0
    stopped = ""
    while rt.status == "running" and steps < 3 * max_decisions + 10:
        if time.time() - t0 > budget_s:
            stopped = f"wall budget {budget_s:.0f} s reached"
            rt._finish("stopped", stopped)
            break
        rt.step()
        steps += 1
    if rt.status == "running":
        rt._finish("stopped", "step cap reached")
    rt.close()
    final = verifier.verify(task)
    m = measure_objective(agent, task, tools, request_tool=REQUEST_TOOL)
    out = {"family": family, "problem": problem, "world_seed": wseed, "objective_id": objective_id,
           "unavailable_permitted_tools": unavailable, "n_tools": len(tools),
           "runtime_status": rt.status, "reason": str(rt.status_reason)[:200], "stopped": stopped,
           "verified_status": final.status, "verified_value": float(final.value), "target": float(final.target),
           "achieved": final.status == "achieved", "steps": steps, "wall_s": time.time() - t0,
           "seconds_per_decision": (time.time() - t0) / max(1, m["decisions"]),
           "compute": {"seconds": dict(timed.seconds)}, "counters": dict(rt.counters),
           "agent_counters": {k2: v for k2, v in dict(agent.counters).items()
                              if k2.startswith(("operator_", "prior_", "decisions_"))},
           "operator_report_entries": (len(agent.operator_report.rows()) - rep0) if hasattr(agent,
                                                                                            "operator_report") else 0,
           "learning_updates": _learning_counts(agent.run_dir, t0), **m}
    if family in ("PLAN", "PLANWEB", "PLANDOC") and comp.plan is not None:
        out["staging_logs"] = comp.plan.logs_since(objective_id)
    if hasattr(agent, "direct_stats"):
        out["direct_stats"] = dict(agent.direct_stats)
    sel = [r.decision.diagnostics.get("selection") for r in agent.store.trajectory(task.objective_id)
           if r.decision is not None and isinstance(r.decision.diagnostics, dict)]
    pr = [s.get("prior_residual") for s in sel if isinstance(s, dict) and isinstance(s.get("prior_residual"), dict)]
    if pr:
        out["prior_residual"] = {"decisions": len(pr),
                                 "mean_share_tv": sum(float(x.get("share_tv", 0.0)) for x in pr) / len(pr),
                                 "max_weight": max(float((x.get("weight") or {}).get("weight", 0.0)) for x in pr),
                                 "last_weight": pr[-1].get("weight"), "fallbacks": sum(1 for x in pr
                                                                                       if "fallback" in x)}
    errs = [r.decision.diagnostics.get("prior_error") for r in agent.store.trajectory(task.objective_id)
            if r.decision is not None and isinstance(r.decision.diagnostics, dict)
            and r.decision.diagnostics.get("prior_error")]
    if errs:
        out["prior_errors"] = {"n": len(errs), "first": errs[0]}
    return out


def _learning_counts(run_dir: str, since: float) -> Dict[str, int]:
    """Learning-update records written since ``since`` (fast / frequent / slow), from the learner's own log."""
    out: Dict[str, int] = collections.Counter()
    for name in ("learner_updates.jsonl",):
        p = os.path.join(run_dir, "learner", name)
        try:
            with open(p) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if float(r.get("ts", 0.0) or 0.0) >= since - 1.0:
                        out[str(r.get("timescale", "?"))] += 1
        except OSError:
            pass
    return dict(out)


# ================================================================================================ commands
def _plan(s: str) -> List[Tuple[str, str]]:
    out = []
    for item in s.split(","):
        fam, _, prob = item.strip().partition(":")
        if fam:
            out.append((fam.upper(), prob))
    return out


def cmd_run(a: argparse.Namespace) -> int:
    import torch
    from ..validation import OffsetClock
    torch.set_num_threads(max(1, int(a.threads)))
    root = os.path.abspath(a.root)
    name = a.arm_name or a.arm
    run_dir = os.path.abspath(a.continue_from) if a.continue_from else os.path.join(root, f"{name}_s{a.seed}")
    os.makedirs(run_dir, exist_ok=True)
    clock = OffsetClock()            # wall time that jumps on waits (as eval.oe_runner): a wait costs no hold time
    cfg = arm_config(a.arm, a.seed, real=not a.cpu, sets=a.set)
    res: Dict[str, Any] = {"arm": a.arm, "arm_name": name, "learn_budget_s": a.learn_budget_s, "seed": a.seed, "plan": a.plan, "decisions": a.decisions,
                           "plan_decisions": a.plan_decisions, "run_dir": run_dir, "continued": bool(a.continue_from),
                           "overrides": list(a.set), "objectives": [], "started": time.time(),
                           "code": os.environ.get("CAM_LIVE_EVAL_COMMIT", "")}
    if a.resume and os.path.exists(a.out):                # a later hold of the same run: objectives are appended
        with open(a.out) as f:
            res = json.load(f)
        res["plan"] = res.get("plan", "") + "+" + a.plan
    first_index = len(res["objectives"])
    lock = contextlib.nullcontext()
    if not a.cpu and not a.no_lock:
        from ..nn.gpu import gpu_lock
        lock = gpu_lock(timeout_s=a.lock_timeout_s)
    t_start = time.time()
    with lock:
        res["lock_acquired_after_s"] = time.time() - t_start
        t_hold = time.time()
        agent = build_arm(a.arm, cfg, os.path.join(run_dir, "agent"), clock)
        ck = os.path.join(run_dir, "agent_checkpoint")
        if (a.continue_from or a.resume) and os.path.isdir(ck):
            agent.load(ck)
            res.setdefault("restored_from", []).append(ck)
            res["restore_report"] = getattr(agent, "restore_report", None)
        res["agent_settings"] = {k: getattr(agent.settings, k) for k in (
            "selection_rule", "use_backbone", "proposer_samples", "proposer_k", "proposer_max_new_tokens",
            "proposer_memory_chars", "operator_requests", "novelty", "learning", "planner", "proposal_learning",
            "proposer_resources", "adapters")}
        res["learner_settings"] = {k: getattr(agent.learner.settings, k, None) for k in ("adapter_every",
                                                                                      "slow_batch_size")}
        res["agent_class"] = type(agent).__name__
        comp = Computers(os.path.join(root, f"computers_{name}{a.tag}_s{a.seed}"), clock)
        try:
            for i, (fam, prob) in enumerate(_plan(a.plan), start=first_index):
                left = a.hold_s - (time.time() - t_hold)
                if left < 120:
                    res["objectives"].append({"family": fam, "problem": prob, "skipped": "hold budget used up"})
                    continue
                oid = f"{name}{'C' if a.continue_from else ''}{a.tag}-{fam}-{prob}-{a.seed}-{i}"
                nd = a.plan_decisions if fam in ("PLAN", "PLANWEB", "PLANDOC") else a.decisions
                wseed = 1000 * a.seed + i if fam in ("SW", "MECH") else a.seed
                if fam == "MECH" and prob.isdigit():
                    wseed = int(prob)
                try:
                    odir = os.path.join(run_dir, f"obj{i:02d}{'c' if a.continue_from else ''}{a.tag}")
                    r = run_one(agent, comp, fam, prob, wseed, oid, odir, clock, max_decisions=nd, k=a.k,
                                budget_s=min(a.objective_s, left - 60), learn_budget_s=a.learn_budget_s)
                except Exception as e:  # noqa: BLE001 — recorded; the next objective still runs
                    import traceback
                    r = {"family": fam, "problem": prob, "objective_id": oid, "error": f"{type(e).__name__}: {e}",
                         "traceback": traceback.format_exc()[-3000:]}
                res["objectives"].append(r)
                with open(a.out, "w") as f:
                    json.dump(res, f, default=str, indent=1)
                print(json.dumps({k2: r.get(k2) for k2 in ("objective_id", "achieved", "verified_value", "decisions",
                                                           "executable_rate", "identical_repeats", "operator_requests",
                                                           "notes_written", "pages_visited_distinct",
                                                           "seconds_per_decision", "error")}, default=str), flush=True)
            if not a.no_save:
                import shutil
                try:
                    tmp = ck + ".new"
                    shutil.rmtree(tmp, ignore_errors=True)
                    agent.save(tmp)
                    shutil.rmtree(ck, ignore_errors=True)
                    os.rename(tmp, ck)
                    res["saved"] = ck
                except Exception as e:  # noqa: BLE001 — recorded
                    res["save_error"] = f"{type(e).__name__}: {e}"
        finally:
            comp.close()
            with contextlib.suppress(Exception):
                agent.close()
        res["hold_s"] = time.time() - t_hold
    res["wall_s"] = time.time() - t_start
    with open(a.out, "w") as f:
        json.dump(res, f, default=str, indent=1)
    return 0


def cmd_remeasure(a: argparse.Namespace) -> int:
    """Recompute the record-based measures of a finished run from the agent's experience store (same function as
    the run; e.g. after a measure definition changed). Rewrites the measured fields in place, keeps the rest."""
    from ..credit.replay import SqliteExperienceStore
    from ..harness.operator_requests import REQUEST_TOOL
    with open(a.result) as f:
        res = json.load(f)
    store = SqliteExperienceStore(os.path.join(res["run_dir"], "agent", "learner", "experience.sqlite"), durable=False)

    class _A:
        pass
    ag = _A()
    ag.store = store
    for o in res.get("objectives", []):
        if "objective_id" not in o or "error" in o:
            continue
        recs = [r for r in store.trajectory(o["objective_id"]) if r.decision is not None]

        class _T:
            objective_id = o["objective_id"]
        m = measure_objective(ag, _T(), [], request_tool=REQUEST_TOOL, records=recs)
        keep_info = o.get("information_only_actions_ok")
        o.update(m)
        o["information_only_actions_ok"] = keep_info              # needs the tool descriptors: kept from the run
    res["remeasured_with"] = os.environ.get("CAM_LIVE_EVAL_COMMIT", "worktree")
    with open(a.out or a.result, "w") as f:
        json.dump(res, f, default=str, indent=1)
    return 0


TABLE_FIELDS = ("achieved", "verified_value", "decisions", "executable_rate", "identical_repeats", "refusals_ignored",
                "repeated_failures", "longest_identical_run", "operator_requests", "operator_report_entries",
                "notes_written", "pages_visited_distinct", "information_only_actions_ok", "waits", "follow_up_rate",
                "distinct_operations", "chosen_backbone_fraction", "seconds_per_decision")


def table(paths: Sequence[str]) -> str:
    rows = []
    for p in paths:
        with open(p) as f:
            r = json.load(f)
        for o in r.get("objectives", []):
            if "error" in o or "skipped" in o:
                rows.append(f"| {r.get('arm_name') or r['arm']}{'C' if r.get('continued') else ''} | {o.get('family')}:{o.get('problem')} | "
                            + (o.get("error") or o.get("skipped") or "")[:80] + " |" + " |" * (len(TABLE_FIELDS) - 1))
                continue
            vals = []
            for k in TABLE_FIELDS:
                v = o.get(k)
                vals.append("" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v)))
            extra = ""
            if o.get("staging_logs"):
                sl = o["staging_logs"]
                extra = f" web {sl.get('web_pages_ok')}"
                if "web_links_followed" in sl:
                    extra += f" / links {sl.get('web_links_followed')} / searches {sl.get('web_searches')}"
            rows.append(f"| {r.get('arm_name') or r['arm']}{'C' if r.get('continued') else ''} | {o['family']}:{o['problem']}{extra} | "
                        + " | ".join(vals) + " |")
    head = "| arm | objective | " + " | ".join(TABLE_FIELDS) + " |\n|" + "---|" * (len(TABLE_FIELDS) + 2)
    return head + "\n" + "\n".join(rows)


def cmd_table(a: argparse.Namespace) -> int:
    t = table(a.paths)
    if a.markdown:
        with open(a.markdown, "w") as f:
            f.write(t + "\n")
    print(t)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cam_live.eval.competence")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("--arm", choices=ARMS, required=True)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--plan", required=True)
    s.add_argument("--decisions", type=int, default=12)
    s.add_argument("--plan-decisions", dest="plan_decisions", type=int, default=20)
    s.add_argument("--root", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--resume", action="store_true", help="a later hold of the same run (checkpoint + output file)")
    s.add_argument("--continue-from", dest="continue_from", default="",
                   help="arm C: the run directory of an earlier run of the same arm (its agent checkpoint)")
    s.add_argument("--k", type=int, default=16)
    s.add_argument("--tag", default="", help="suffix of objective ids / directories (several continuations of a run)")
    s.add_argument("--learn-budget-s", dest="learn_budget_s", type=float, default=30.0,
                   help="the runtime's per-step learning budget (wall seconds); large = every planned step runs")
    s.add_argument("--arm-name", dest="arm_name", default="", help="label of the arm in ids / outputs (ablations)")
    s.add_argument("--hold-s", dest="hold_s", type=float, default=820.0)
    s.add_argument("--objective-s", dest="objective_s", type=float, default=600.0)
    s.add_argument("--lock-timeout-s", dest="lock_timeout_s", type=float, default=7200.0)
    s.add_argument("--threads", type=int, default=4)
    s.add_argument("--cpu", action="store_true", help="tiny CPU backbone: plumbing only, never substantive")
    s.add_argument("--no-lock", dest="no_lock", action="store_true")
    s.add_argument("--no-save", dest="no_save", action="store_true")
    s.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    s.set_defaults(fn=cmd_run)
    r = sub.add_parser("remeasure")
    r.add_argument("result")
    r.add_argument("--out", default="")
    r.set_defaults(fn=cmd_remeasure)
    t = sub.add_parser("table")
    t.add_argument("paths", nargs="+")
    t.add_argument("--markdown", default="")
    t.set_defaults(fn=cmd_table)
    a = ap.parse_args(list(sys.argv[1:] if argv is None else argv))
    return int(a.fn(a) or 0)


if __name__ == "__main__":
    sys.exit(main())

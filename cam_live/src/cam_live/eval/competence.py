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

ARMS = ("A", "B", "Bp", "C", "D")
#: LL / LA (amendment 2026-11-29c section 7): the arms over the CB loop (Bp = the existing globally gated CAM, that
#: amendment's arm B). C: the locally calibrated residual with persistent neural learning (predict.trust); D: C with
#: controlled uncertainty-driven exploration. Arm E (transfer through weights alone) is any arm with
#: ``--init-from CKPT --init-mode weights``, compared with the same arm fresh (``eval.arms``). Applied before ``--set``.
ARM_SETS: Dict[str, Dict[str, Any]] = {
    "C": {"agent.selection_rule": "calibrated_residual"},
    "D": {"agent.selection_rule": "calibrated_residual", "la.experiments": True, "la.exp_rate": 0.1}}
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
                # BB: what the generator wrote when nothing was valid (evaluation record; the last 6 per objective)
                self.direct_failures = (getattr(self, "direct_failures", []) + [{
                    "raw": [str(x)[:1500] for x in (stats.get("raw") or [])][:3],
                    "rejection_reasons": stats.get("rejection_reasons"), "n_items": stats.get("n_items"),
                    "invalid_by_operation": dict(invalid)}])[-6:]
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
                                                                             "prompt_fit", "raw", "prompt_sha256",
                                                                             "prompt_chars", "prompt_tools",
                                                                             "inputs_sha256", "seconds", "format",
                                                                             "sampling")}})
            if ps.get("prompt_text"):                     # BB: agent.keep_prompts (the exact prompt, for the dump)
                d.diagnostics["generation"]["prompt"] = ps["prompt_text"]
            if ps.get("thinking") is not None:            # BB: agent.proposer_think_tokens
                d.diagnostics["generation"].update({k: ps.get(k) for k in ("thinking", "think_finished",
                                                                          "think_seconds")})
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
def arm_config(arm: str, seed: int, *, real: bool = True, sets: Sequence[str] = (), config: str = "") -> Any:
    """The configuration file's defaults (what the live run uses; ``config``: another configuration file, e.g.
    configs/ornith_live.yaml - a live configuration whose checkpoints the live run warm-starts from) plus the arm's
    agent settings; ``sets`` are further ``KEY=VALUE`` overrides (``eval.oe_runner.apply_overrides``), recorded."""
    from ..config import CamLiveConfig
    from .oe_runner import apply_overrides
    cfg = CamLiveConfig.load(config or None) if real else CamLiveConfig.debug()
    cfg.device = "cuda" if real else "cpu"
    if not real:
        cfg.backbone.tiny_vocab = 4096
    cfg.seed = int(seed)
    a = dict(cfg.sections.get("agent", {}))
    a.update({"A": A_AGENT, "B": B_AGENT, "Bp": BP_AGENT, "C": BP_AGENT, "D": BP_AGENT}[arm])
    a.update(durable=False, id_salt=f"competence-{seed}")
    if not real:
        a["proposer_max_new_tokens"] = 48
    cfg.sections["agent"] = a
    apply_overrides(cfg, [f"{k}={json.dumps(v)}" for k, v in ARM_SETS.get(arm, {}).items()] + list(sets))
    return cfg


def build_arm(arm: str, cfg: Any, run_dir: str, clock: Any, generator: Optional[Dict[str, Any]] = None) -> Any:
    from ..agent import CamLiveAgent
    cls = _backbone_direct_class() if arm == "A" else CamLiveAgent
    agent = cls(cfg, run_dir, clock=clock)
    if generator:
        # Workstream A (redirection 2026-11-29b): another frozen pretrained model writes arm A's actions, in CAM's
        # prompt format or in its native tool-call format (eval.frozen); the agent around it (records, digest,
        # OWN RECORDS, feasibility) is the same
        from .frozen import FrozenLM, FrozenProposer
        lm = FrozenLM(generator["repo"], generator.get("revision", ""), remote_code=bool(generator.get("remote_code")),
                      device=generator.get("device", "cuda"))
        agent.proposer = FrozenProposer(lm, agent.proposer, fmt=generator.get("format", "native"),
                                        think_tokens=int(generator.get("think", 0)),
                                        max_new_tokens=int(generator.get("tokens", 384)))
    return agent


def generator_config(seed: int, sets: Sequence[str] = (), config: str = "") -> Any:
    """Arm A's agent around an external frozen generator: the configuration file's agent settings (what the live
    run uses) with the tiny backbone and debug core on the CPU - arm A uses neither for its decisions (no learning,
    no latent, no prior); the generator holds the GPU."""
    cfg = arm_config("A", seed, real=True, sets=sets, config=config)
    cfg.device = "cpu"
    cfg.backbone.name, cfg.backbone.revision, cfg.backbone.tiny_vocab = "tiny", "", 4096
    cfg.core = cfg.core.apply_scale("debug")
    return cfg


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
    rehearsal's ``staging_policy``, which mirrors the deployment (AU, 2e45f8b8): the neutral web is a non-owned site
    (navigation allowed, input on a page unavailable), and the staging guild is managed as the live guild under the
    standing profile ``owned-infrastructure-1`` - routine writes execute against the staging Discord with the live
    rate limits, floors and unavailable list; nothing is queued and nothing waits for an operator. The staging
    token is a run-time random string stored through ``harness.credentials``."""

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


# ------------------------------------------------------------------------------------------------ WEBFACT (BB)
#: a generic staging parts catalogue: an index of categories, one page per category listing its parts, one page per
#: part with its catalogue number, and ``/search?q=``. A part's number is shown only on the part's own page, so the
#: verified answer needs navigation (index -> category -> part, or search -> part). Nothing here is about the
#: planning task, communities or Discord.
FACT_CATEGORIES: Dict[str, Tuple[str, ...]] = {
    "fasteners": ("hex bolt M6", "wing nut M8", "flat washer 10 mm", "wood screw 4x40", "blind rivet 3.2 mm",
                  "threaded rod M10"),
    "electrical": ("copper wire 1.5 mm2", "toggle switch", "glass fuse 5 A", "terminal block 12-way",
                   "cable gland M20", "LED panel 30 cm"),
    "plumbing": ("ball valve 15 mm", "elbow joint 22 mm", "pipe clamp 32 mm", "bottle drain trap", "tap washer set",
                 "PTFE sealing tape"),
    "garden": ("hose connector", "bypass pruning shears", "seed tray", "watering can 5 l", "trellis panel",
               "soil sieve"),
}


def fact_catalogue(seed: int) -> Dict[str, Dict[str, str]]:
    """part id -> {name, category, number, text} of the seeded catalogue (numbers differ per seed)."""
    import random as _random
    r = _random.Random(f"webfact:{seed}")
    out: Dict[str, Dict[str, str]] = {}
    for cat, names in FACT_CATEGORIES.items():
        for name in names:
            pid = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
            num = "".join(r.choice("ABCDEFGHJKLMNPRSTUVWXYZ") for _ in range(2)) + f"-{r.randrange(1000, 10000)}" \
                  f"-{r.randrange(10)}"
            stock = r.randrange(0, 400)
            out[pid] = {"name": name, "category": cat, "number": num,
                        "text": f"{name[0].upper() + name[1:]}, category {cat}. Units in stock: {stock}."}
    return out


def fact_target(seed: int) -> str:
    import random as _random
    return _random.Random(f"webfact:{seed}:target").choice(sorted(fact_catalogue(seed)))


def fact_web_page(cat_items: Dict[str, Dict[str, str]], path: str, query: Dict[str, List[str]]
                  ) -> Tuple[int, str, List[str]]:
    """(status, html, linked paths) of the catalogue site."""
    import html as _html

    def page(title: str, body: str) -> str:
        return (f'<!doctype html><html><head><meta charset="utf-8"><title>{_html.escape(title)}</title></head><body>'
                f'<h1>{_html.escape(title)}</h1>{body}<p><a href="/">Catalogue index</a> | '
                f'<a href="/search">Search</a></p></body></html>')
    if path in ("", "/"):
        links = [f"/category/{c}" for c in FACT_CATEGORIES]
        items = "".join(f'<li><a href="/category/{c}">{c[0].upper() + c[1:]}</a></li>' for c in FACT_CATEGORIES)
        return 200, page("Parts catalogue", f"<p>Categories:</p><ul>{items}</ul>"), links
    if path.startswith("/category/") and path[10:] in FACT_CATEGORIES:
        c = path[10:]
        ids = [k for k, v in cat_items.items() if v["category"] == c]
        links = [f"/part/{k}" for k in ids]
        items = "".join(f'<li><a href="/part/{k}">{_html.escape(cat_items[k]["name"])}</a></li>' for k in ids)
        return 200, page(f"Category: {c}", f"<ul>{items}</ul>"), links
    if path.startswith("/part/") and path[6:] in cat_items:
        v = cat_items[path[6:]]
        body = (f"<p>{_html.escape(v['text'])}</p><p>Catalogue number: <b>{_html.escape(v['number'])}</b></p>"
                f'<p><a href="/category/{v["category"]}">Back to {v["category"]}</a></p>')
        return 200, page(v["name"], body), [f"/category/{v['category']}"]
    if path == "/search":
        q = (query.get("q") or [""])[0].strip().lower()
        form = ('<form action="/search" method="get"><label>Query <input name="q" type="text"></label>'
                '<button type="submit">Search</button></form>')
        if not q:
            return 200, page("Search", form), []
        words = [w for w in q.split() if w]
        hits = [k for k, v in cat_items.items() if all(w in (v["name"] + " " + v["category"]).lower() for w in words)]
        links = [f"/part/{k}" for k in hits]
        res = ("<ol>" + "".join(f'<li><a href="/part/{k}">{_html.escape(cat_items[k]["name"])}</a></li>'
                                for k in hits) + "</ol>") if hits else "<p>No results.</p>"
        return 200, page(f"Search: {q}", form + res), links
    return 404, "<!doctype html><title>Not found</title><p>Not found.</p>", []


def serve_fact_web(log: Any, host: str, port: int) -> Any:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlsplit

    class H(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            u = urlsplit(self.path)
            q = parse_qs(u.query)
            status, body, links = fact_web_page(srv.catalogue, u.path, q)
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
    srv = ThreadingHTTPServer((host, int(port)), H)
    srv.daemon_threads = True
    srv.catalogue = {}
    threading.Thread(target=srv.serve_forever, daemon=True, name="staging-fact-web").start()
    return srv


class FactVerifier:
    """WEBFACT verifier: ``answer.txt`` in the workspace contains the part's catalogue number (1) or not (0)."""

    def __init__(self, workspace: str, number: str, clock: Any):
        from .openended import _Signer
        self._signer = _Signer(b"webfact-verifier-key")
        self.workspace, self.number, self.clock = workspace, number, clock
        self.history: List[Dict[str, Any]] = []

    def score(self) -> Dict[str, Any]:
        try:
            with open(os.path.join(self.workspace, "answer.txt"), encoding="utf-8", errors="replace") as f:
                txt = f.read(10000)
        except OSError:
            txt = None
        ok = txt is not None and re.search(r"(?<![A-Za-z0-9])" + re.escape(self.number) + r"(?![A-Za-z0-9])",
                                           txt) is not None
        info = {"value": 1.0 if ok else 0.0, "missing": txt is None}
        self.history.append({"t": float(self.clock.now()), **info})
        return info

    def verify(self, task: Any) -> Any:
        from ..contracts import GoalStatus, VerifiedOutcome
        v = self.score()["value"]
        o = VerifiedOutcome(objective_id=task.objective_id, status=GoalStatus.ACHIEVED if v >= 1.0 else
                            GoalStatus.PENDING, value=float(v), target=1.0, evaluated_at=float(self.clock.now()),
                            notes="answer.txt holds the part's catalogue number")
        o.signature = self._signer._sign(o)
        return o

    def check_signature(self, outcome: Any) -> bool:
        return self._signer.check_signature(outcome)

    def measure(self, queries: Sequence[Any]) -> List[Any]:
        from ..contracts import OutcomeObservation, OutcomeStatus
        out, sc = [], None
        for q in queries:
            if q.metric != "webfact.correct":
                out.append(OutcomeObservation(q.query_id, OutcomeStatus.UNOBSERVABLE, source="verifier:webfact"))
                continue
            sc = sc or self.score()
            out.append(OutcomeObservation(q.query_id, OutcomeStatus.OBSERVED, float(sc["value"]),
                                          source="verifier:webfact"))
        return out


class FactComputer:
    """The WEBFACT family: the catalogue site served by this process and one persistent computer (sandbox
    workspace, structured browser, HTTP client, authorization service; ``eval.openended.OpenEndedComputer`` with
    the browser modality) across objectives; the workspace is emptied between objectives."""

    def __init__(self, root: str, clock: Any, *, port: int = 0):
        from .openended import OpenEndedComputer
        self.clock = clock
        self.weblog = _WebLog()
        self.web = serve_fact_web(self.weblog, "127.0.0.1", port)
        self.url = f"http://127.0.0.1:{self.web.server_address[1]}"
        self.oe = OpenEndedComputer(root, clock, modalities=("internal", "structured_browser", "code", "api"))
        self.marks: Dict[str, int] = {}

    def open(self, family: str, problem: str, seed: int, objective_id: str, *, max_decisions: int
             ) -> Tuple[Any, Any, Any, Any]:
        from ..contracts import Limits, TaskSpec
        from ..harness.auth import PolicyService
        from ..harness.env import ComputerEnvironment
        from ..harness.factories import all_executors
        from .openended import _ToolFilter
        oe = self.oe
        oe._clear_workspace()
        self.web.catalogue = fact_catalogue(seed)
        part = self.web.catalogue[fact_target(seed)]
        host = self.url.replace("http://", "")
        task = TaskSpec(objective_id=objective_id,
                        objective=(f"The parts catalogue at {self.url}/ lists a part named \"{part['name']}\". Write "
                                   f"that part's catalogue number, exactly as the catalogue shows it, into a file "
                                   f"answer.txt in your workspace."),
                        success={"verifier": "answer_file", "metric": "webfact.correct", "target": 1.0},
                        family="staging/webfact", interfaces=["structured_browser", "code", "api", "internal"],
                        resources={"owned": [host, self.url], "preauthorized": [host], "read": [host]},
                        limits=Limits(duration_s=6 * 3600.0, money=1.0, compute_s=0.0,
                                      max_external_actions=10 * max_decisions, max_decisions=int(max_decisions)),
                        data_permissions={"aggregate_metrics": True}, mode="staging")
        if oe.policy is None:
            oe.policy = PolicyService(os.path.join(oe.root, "auth_state"), clock=self.clock)
            oe.policy.register_local_service(host, "operator", "staging parts catalogue")
        oe.policy.register_task(task, "operator")
        if oe.env is None:
            exec_dir = os.path.join(oe.root, "exec")
            oe.env = ComputerEnvironment(exec_dir, oe.policy, clock=self.clock, secrets=oe.policy.secrets_handle(),
                                         provenance="staging")
            for ex in all_executors(exec_dir, self.clock, env=oe.env, policy=oe.policy,
                                    secrets=oe.policy.secrets_handle(), task=task, browser_enabled=True,
                                    sandbox_workspace=oe.workspace, exclude=("visual", "skill")):
                oe.env.register(ex)
        self.marks[objective_id] = len(self.weblog.rows)
        return _ToolFilter(oe.env), oe.policy, FactVerifier(oe.workspace, part["number"], self.clock), task

    def logs_since(self, objective_id: str) -> Dict[str, Any]:
        web = self.weblog.rows[self.marks.get(objective_id, 0):]
        linked: set = set()
        follows = 0
        for r in web:
            if r.get("path") in linked and r.get("status") == 200:
                follows += 1
            linked |= set(r.get("links") or [])
        return {"web_requests": len(web), "web_pages_ok": sum(1 for r in web if r.get("status") == 200),
                "web_links_followed": follows,
                "web_searches": sum(1 for r in web if r.get("path") == "/search" and r.get("q")),
                "web_search_queries": [r.get("q") for r in web if r.get("path") == "/search" and r.get("q")][:20],
                "web_distinct_paths": sorted({r.get("path", "") for r in web if r.get("status") == 200}),
                "part_pages_ok": sum(1 for r in web if str(r.get("path", "")).startswith("/part/")
                                     and r.get("status") == 200)}

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.web.shutdown()
        self.oe.close()


# ------------------------------------------------------------------------------------------------ RESEARCH (WA)
class ResearchComputer:
    """RESEARCH (Workstream A, redirection 2026-11-29b sections 2 and 4): a read-only internet research task file
    (mode live, e.g. ``tasks/research/research_readonly_1.yaml``) under the operator's signed authorization record,
    on a computer built as a live run builds it (the authorization service with the task and the record registered,
    every executor of the task's interfaces); the verifier's source is :func:`eval.research.grounded_answer_source`
    over this objective's own environment records. The task file is used exactly as signed (objective id, limits:
    its own ``max_decisions`` binds). Nothing here signs or widens anything: without a valid record the
    authorization service refuses live actions."""

    def __init__(self, root: str, clock: Any, *, task_path: str, authorization: str, operator_pub: str):
        self.root, self.clock = os.path.abspath(root), clock
        self.task_path, self.authorization, self.operator_pub = task_path, authorization, operator_pub
        os.makedirs(self.root, exist_ok=True)

    def open(self, family: str, problem: str, seed: int, objective_id: str, *, max_decisions: int,
             run_dir: str = "") -> Tuple[Any, Any, Any, Any]:
        import shutil
        from ..harness.auth.policy import PolicyService
        from ..harness.service import build_environment
        from ..runtime.tasks import load_task
        from ..runtime.verifier import build_verifier
        from .research import grounded_answer_source
        if not (self.task_path and self.authorization and self.operator_pub):
            raise RuntimeError("RESEARCH needs --research-task, --authorization and --operator-pub")
        # one signed record per task file: "{n}" in either path is the objective's problem (RESEARCH:3 -> 3)
        task_path = self.task_path.replace("{n}", str(problem))
        authorization = self.authorization.replace("{n}", str(problem))
        R = os.path.abspath(run_dir or os.path.join(self.root, objective_id))
        keys = os.path.join(R, "auth", "keys")
        os.makedirs(keys, exist_ok=True)
        shutil.copyfile(self.operator_pub, os.path.join(keys, "operator.pub"))
        task = load_task(task_path, for_run=True)
        if task.mode != "live":
            raise RuntimeError(f"{task_path}: RESEARCH runs a live (read-only) task, not {task.mode!r}")
        policy = PolicyService(R, clock=self.clock)
        policy.register_task(task, "operator")
        with open(authorization) as f:
            policy.register_live_authorization(json.load(f), "operator")
        exec_dir = os.path.join(R, "exec_" + task.objective_id)
        env = build_environment(exec_dir, policy, provenance=task.mode, clock=self.clock,
                                secrets=policy.secrets_handle(), compose="all", task=task)
        source = grounded_answer_source(task, exec_dir)
        verifier = build_verifier(task, os.path.join(R, "verifier_" + task.objective_id), self.clock, source,
                                  log_path=os.path.join(R, f"verifier_{task.objective_id}.jsonl"), operator_dir=R)
        self.last_source = source
        return env, policy, verifier, task


#: BB / G4L-6: fixed ports of the services whose addresses enter the prompts (offsets from ``--port-base``); PLAN's
#: staging Discord and web are fixed by the rehearsal tool (18471 / 18472)
PORT_OFFSETS = {"mech": 0, "fact": 1, "structured": 2, "canvas": 3, "dynamic": 4, "variants": 5, "labsite": 6}


def fixed_ports(base: int) -> Dict[str, int]:
    return {k: (int(base) + v if int(base) > 0 else 0) for k, v in PORT_OFFSETS.items()}


class Computers:
    """SW / MECH -> ``eval.openended.OpenEndedComputer``, CU -> ``eval.oe_runner.CUComputer``, PLAN ->
    :class:`PlanComputer`, WEBFACT -> :class:`FactComputer` (each created on first use, persistent across
    objectives). ``ports``: :func:`fixed_ports` (0 = any free port)."""

    def __init__(self, root: str, clock: Any, ports: Optional[Dict[str, int]] = None,
                 research: Optional[Dict[str, str]] = None):
        self.root, self.clock = root, clock
        self.ports = dict(ports or {})
        self.research = dict(research or {})       # RESEARCH: task_path, authorization, operator_pub
        self.oe: Any = None
        self.cu: Any = None
        self.plan: Any = None
        self.fact: Any = None
        self.res: Any = None

    def open(self, family: str, problem: str, seed: int, objective_id: str, *, max_decisions: int,
             run_dir: str = "") -> Tuple[Any, Any, Any, Any]:
        if family in ("PLAN", "PLANWEB", "PLANDOC"):
            if self.plan is None:
                self.plan = PlanComputer(os.path.join(self.root, "plan"), self.clock, content=family == "PLANDOC")
            return self.plan.open(family, problem, seed, objective_id, max_decisions=max_decisions, run_dir=run_dir)
        if family == "CU":
            if self.cu is None:
                from .oe_runner import CUComputer
                ports = {k: v for k, v in self.ports.items() if k in ("structured", "canvas", "dynamic", "variants",
                                                                     "labsite") and v}
                self.cu = CUComputer(self.root, self.clock, ports=ports or None)
            return self.cu.open(family, problem, seed, objective_id, max_decisions=max_decisions)
        if family == "RESEARCH":
            if self.res is None:
                self.res = ResearchComputer(os.path.join(self.root, "research"), self.clock, **self.research)
            return self.res.open(family, problem, seed, objective_id, max_decisions=max_decisions, run_dir=run_dir)
        if family == "WEBFACT":
            if self.fact is None:
                self.fact = FactComputer(os.path.join(self.root, "fact"), self.clock, port=self.ports.get("fact", 0))
            return self.fact.open(family, problem, seed, objective_id, max_decisions=max_decisions)
        if self.oe is None:
            from .openended import OpenEndedComputer
            self.oe = OpenEndedComputer(os.path.join(self.root, "computer"), self.clock,
                                        mech_port=self.ports.get("mech", 0), fresh_env=True)
        return self.oe.open(family, problem, seed, objective_id, max_decisions=max_decisions)

    def close(self) -> None:
        for c in (self.oe, self.cu, self.plan, self.fact):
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


#: agent calls that run the backbone / core on the GPU (guarded against out-of-memory on the shared GPU)
_GPU_CALLS = ("propose", "evaluate", "update_beliefs", "internal_rewards", "learn", "meta_learn")


def warm_start_layout(ck: str, agent_dir: str) -> str:
    """The final checkpoint ``ck`` also as ``<agent_dir>/checkpoints/final`` (hard links: no copy): the layout of a
    run directory, in which a lifetime warm start (credit.checkpoint.resolve_warm_source) finds the source run and
    its experience store (``<agent_dir>/learner``) - from ``ck`` alone it finds no store and refuses the retention
    replay (measured on OC's checkpoint). Returns the path to pass as ``--init-from``."""
    import shutil
    dst = os.path.join(agent_dir, "checkpoints", "final")
    shutil.rmtree(dst, ignore_errors=True)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copytree(ck, dst, copy_function=os.link)
    return dst


class OffloadRoot:
    """What the runtime's GPU offload (runtime.gpu_cycle.GpuOffload, AU) walks in this harness: arm A's frozen
    generator module first, then the agent itself - not through the Timed / OomGuard proxies around it. Walked from
    the runtime's agent (``Timed(OomGuard(agent))``), the generator's module sits at depth 5 = the walk's limit
    (RORN, 2026-11-29: 0 offloads in four objectives although it waited 136-297 s for the lock with 18 GB
    resident); from here it is at depth 1, the agent's own model at 2, its learner's optimizers at 4."""

    def __init__(self, agent: Any):
        lm = getattr(getattr(agent, "proposer", None), "lm", None)
        self.generator = getattr(lm, "lm", None)
        self.agent = agent


def attach_lease(rt: Any, lease: Any, agent: Any) -> Dict[str, Any]:
    """The bounded GPU hold of one objective's runtime (runtime.gpu_cycle.attach) with AU's offload while the lease
    is not held for long (runtime.gpu_offload, default on): the objective-start wait for the lock offloads too (the
    lease is attached after it; before, this wait kept the model resident), whatever a previous objective's runtime
    left on the host is restored first (attach starts a fresh GpuOffload, which would not know it), and the offload
    walks :class:`OffloadRoot`. Returns the offload settings."""
    from ..runtime import gpu_cycle
    offload = gpu_cycle.offload_settings(getattr(agent, "cfg", None)) if hasattr(gpu_cycle, "offload_settings") \
        else {}
    on = bool(offload.get("offload"))
    if on:
        lease.offload_after_s = float(offload.get("offload_after_s", gpu_cycle.DEFAULT_OFFLOAD_AFTER_S))
        if getattr(lease, "offload", None) is None:
            lease.offload = gpu_cycle.GpuOffload(OffloadRoot(agent))
    if not lease.held:
        lease.acquire(on_wait=gpu_cycle._waiter(rt, lease) if on else None)
    if on:
        for i in range(10):                            # (a no-op unless something is on the host)
            try:
                gpu_cycle._restore(rt, lease)
                break
            except Exception:  # noqa: BLE001 — e.g. out of memory: another tenant still resident (restore_failed)
                if i == 9:
                    raise
                time.sleep(30.0)
    gpu_cycle.attach(rt, lease, **offload)
    if on:
        walked_by_attach = lease.offload
        lease.offload = gpu_cycle.GpuOffload(OffloadRoot(agent))
        rt.gpu = lease.status()
        # what each walk would move (logged: RORN's offload never moved anything; this shows it at every start)
        try:
            n = {}
            for name, off in (("offload_root", lease.offload), ("runtime_agent", walked_by_attach)):
                ts = off._scan() if off is not None else []
                n[name] = {"cuda_tensors": len(ts), "bytes": int(sum(t.numel() * t.element_size() for t in ts))}
            rt.log.event("gpu_lock", {"what": "offload_scan", **n})
        except Exception as e:  # noqa: BLE001 — a diagnostic only
            rt.log.event("gpu_lock", {"what": "offload_scan", "error": f"{type(e).__name__}: {e}"[:300]})
    return offload


class OomGuard:
    """Transparent proxy (like ``eval.conditions.Timed``): a CUDA out-of-memory error in a GPU-bound agent call -
    another tenant of the shared GPU holding memory the lock does not cover - empties the allocator cache, waits
    until ``free_mb`` are free (at most ``wait_s``) and repeats the call, at most ``retries`` times; counted in
    ``stats``. Without it the runtime records the error, finds no candidate and sleeps to the objective's deadline,
    which ends the objective (measured: 3 of 4 objectives of a B' run on the shared GPU)."""

    def __init__(self, agent: Any, *, retries: int = 6, free_mb: int = 3000, wait_s: float = 600.0):
        object.__setattr__(self, "_a", agent)
        object.__setattr__(self, "stats", collections.Counter())
        object.__setattr__(self, "_cfg", (int(retries), int(free_mb), float(wait_s)))

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._a, name)
        if name not in _GPU_CALLS or not callable(attr):
            return attr

        def wrapped(*a: Any, **kw: Any) -> Any:
            import torch
            retries, free_mb, wait_s = self._cfg
            for i in range(retries + 1):
                try:
                    return attr(*a, **kw)
                except torch.cuda.OutOfMemoryError:
                    self.stats[f"oom:{name}"] += 1
                    if i == retries:
                        raise
                    t0 = time.time()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        while time.time() - t0 < wait_s:
                            free, _ = torch.cuda.mem_get_info()
                            if free >= free_mb * 2 ** 20:
                                break
                            time.sleep(5.0)
                    self.stats["oom_wait_s"] += round(time.time() - t0, 1)
            return attr(*a, **kw)
        return wrapped

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._a, name, value)


def run_one(agent: Any, comp: Computers, family: str, problem: str, wseed: int, objective_id: str, run_dir: str,
            clock: Any, *, max_decisions: int, k: int, budget_s: float, learn_budget_s: float = 30.0,
            lease: Any = None) -> Dict[str, Any]:
    from ..harness.operator_requests import REQUEST_TOOL
    from ..runtime.loop import LiveRuntime, RuntimeConfig
    from .conditions import Timed
    env, policy, verifier, task = comp.open(family, problem, wseed, objective_id, max_decisions=max_decisions,
                                            **({"run_dir": run_dir} if family in ("PLAN", "PLANWEB", "PLANDOC", "RESEARCH")
                                               else {}))
    tools = list(env.discover_tools())
    from .oe_runner import ESSENTIAL_PREFIXES, unavailable_permitted_tools
    unavailable = unavailable_permitted_tools(env, task)
    essential = {**ESSENTIAL_PREFIXES, "PLAN": ("sandbox.", "browser.", "discord."),
                 "PLANWEB": ("sandbox.", "browser.", "discord."),
                 "PLANDOC": ("sandbox.", "browser.", "discord."),
                 "WEBFACT": ("sandbox.", "browser."), "RESEARCH": ("sandbox.", "browser.")}.get(family, ())
    missing = [u for u in unavailable if u["tool"].startswith(essential)]
    if missing:
        # INT3A-2: a run without the tools the objective needs does not test the agent (measured here: a root
        # below a directory the sandbox uid cannot traverse left SW / MECH / PLAN without any sandbox tool)
        raise RuntimeError(f"{objective_id}: tools the objective needs are unavailable: {missing[:4]}")
    agent.attach_verifier(verifier)
    # each family group runs on its own computer (browser, sandbox): the interface the agent last saw belongs to the
    # previous objective's computer, and its element refs do not exist here (measured: a MECH prompt showed the
    # parts catalogue page of the WEBFACT computer). The agent keeps its surface across objectives of one computer.
    kind = {"PLAN": "plan", "PLANWEB": "plan", "PLANDOC": "plan", "CU": "cu", "WEBFACT": "fact"}.get(family, "oe")
    if family in ("SW", "MECH", "GOALFREE"):
        kind = "oe:" + objective_id                    # its own environment per objective (OpenEndedComputer.fresh_env)
    if family == "RESEARCH":
        # every research objective has its own environment (ResearchComputer.open): the page the agent last saw was
        # another browser's (measured: RORN / RORNT objectives 2-4 began on the previous objective's last page, a
        # different one per arm - decision 0 not paired - and its observation ids failed as unknown)
        kind = "research:" + objective_id
    if getattr(comp, "last_kind", kind) != kind and hasattr(agent, "surface"):
        agent.surface = None
    comp.last_kind = kind
    guard = OomGuard(agent)
    timed = Timed(guard)
    rt = LiveRuntime(timed, env, policy, verifier, task, run_dir, clock,
                     RuntimeConfig(fsync=task.mode == "live", candidates_k=k, keep_checkpoints=1, verify_every_s=0.0,
                                   checkpoint_every_s=1e12, journal_every=10 ** 9, journal_min_interval_s=1e12,
                                   learn_budget_s=float(learn_budget_s), meta_budget_s=float(learn_budget_s)))
    if lease is not None:                 # the runtime's bounded GPU hold (runtime.gpu_cycle, as a live run uses it)
        attach_lease(rt, lease, agent)
    t0 = time.time()
    rep0 = len(agent.operator_report.rows()) if hasattr(agent, "operator_report") else 0
    rt.start()
    steps = 0
    stopped = ""
    w0 = float(lease.stats.get("waited_s_total", 0.0)) if lease is not None else 0.0
    while rt.status == "running" and steps < 3 * max_decisions + 10:
        waited = (float(lease.stats.get("waited_s_total", 0.0)) - w0) if lease is not None else 0.0
        if time.time() - t0 - waited > budget_s:          # time spent waiting for the shared GPU is not charged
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
    gw = (float(lease.stats.get("waited_s_total", 0.0)) - w0) if lease is not None else 0.0
    out = {"family": family, "problem": problem, "world_seed": wseed, "objective_id": objective_id,
           "unavailable_permitted_tools": unavailable, "n_tools": len(tools),
           "runtime_status": rt.status, "reason": str(rt.status_reason)[:200], "stopped": stopped,
           "verified_status": final.status, "verified_value": float(final.value), "target": float(final.target),
           "achieved": final.status == "achieved", "steps": steps, "wall_s": time.time() - t0,
           "gpu_wait_s": gw, "seconds_per_decision": (time.time() - t0 - gw) / max(1, m["decisions"]),
           "compute": {"seconds": dict(timed.seconds)}, "counters": dict(rt.counters),
           "agent_counters": {k2: v for k2, v in dict(agent.counters).items()
                              if k2.startswith(("operator_", "prior_", "decisions_"))},
           "operator_report_entries": (len(agent.operator_report.rows()) - rep0) if hasattr(agent,
                                                                                            "operator_report") else 0,
           "learning_updates": _learning_counts(agent.run_dir, t0), **m}
    out["runtime_errors"] = _runtime_errors(run_dir)
    out["oom_retries"] = dict(guard.stats)
    if out["runtime_errors"].get("OutOfMemoryError"):
        out["invalid"] = "CUDA out of memory on the shared GPU during the objective"
    if family in ("PLAN", "PLANWEB", "PLANDOC") and comp.plan is not None:
        out["staging_logs"] = comp.plan.logs_since(objective_id)
    if family == "WEBFACT" and comp.fact is not None:
        out["staging_logs"] = comp.fact.logs_since(objective_id)
    if family == "RESEARCH" and comp.res is not None:     # what the grounded-answer check found (evaluation only)
        out["research"] = dict(getattr(comp.res, "last_source", None).last or {}) if getattr(comp.res, "last_source",
                                                                                            None) else {}
    if hasattr(agent, "direct_stats"):
        out["direct_stats"] = dict(agent.direct_stats)
        out["direct_failures"] = list(getattr(agent, "direct_failures", []))
        agent.direct_failures = []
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


def _runtime_errors(run_dir: str) -> Dict[str, int]:
    """Error events of one objective's runtime log by exception type (e.g. a CUDA out-of-memory error on the
    shared GPU: the decision had no candidate and the runtime slept, which invalidates the objective's measures)."""
    out: Dict[str, int] = collections.Counter()
    try:
        with open(os.path.join(run_dir, "events.jsonl")) as f:
            for line in f:
                if '"error"' not in line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("type") == "error":
                    e = str((r.get("data") or {}).get("error", ""))
                    out[e.split(":", 1)[0][:60] or "?"] += 1
    except OSError:
        pass
    return dict(out)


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
    if a.paired and not (a.resume or a.continue_from) and os.path.isdir(run_dir):
        # a paired arm starts from nothing: a runtime directory left by an earlier attempt would be resumed
        import shutil
        shutil.rmtree(run_dir)
    os.makedirs(run_dir, exist_ok=True)
    clock = OffsetClock()            # wall time that jumps on waits (as eval.oe_runner): a wait costs no hold time
    generator = None
    if a.generator:
        if a.arm != "A":
            raise SystemExit("--generator is an arm-A setting")
        repo, _, rev = a.generator.partition("@")
        generator = {"repo": repo, "revision": rev, "format": a.gen_format, "think": a.gen_think,
                     "tokens": a.gen_tokens, "remote_code": a.gen_remote_code, "device": "cpu" if a.cpu else "cuda"}
    cfg = generator_config(a.seed, a.set, a.config) if generator else arm_config(a.arm, a.seed, real=not a.cpu,
                                                                                  sets=a.set, config=a.config)
    res: Dict[str, Any] = {"arm": a.arm, "arm_name": name, "learn_budget_s": a.learn_budget_s, "seed": a.seed, "plan": a.plan, "decisions": a.decisions,
                           "plan_decisions": a.plan_decisions, "run_dir": run_dir, "continued": bool(a.continue_from),
                           "overrides": list(a.set), "config": os.path.abspath(a.config) if a.config else "",
                           "objectives": [], "started": time.time(),
                           "code": os.environ.get("CAM_LIVE_EVAL_COMMIT", ""),
                           # BB / G4L-6: what a paired comparison needs identical across arms
                           "python_hash_seed": os.environ.get("PYTHONHASHSEED", ""),
                           # what the interpreter actually does: under python -I (the reviewed-remote-code runs) the
                           # environment's PYTHONHASHSEED is ignored and string hashing stays randomized
                           "hash_randomization": int(sys.flags.hash_randomization), "isolated": int(sys.flags.isolated),
                           "ports": fixed_ports(a.port_base), "lease_hold_s": a.lease_hold_s,
                           "generator": generator}
    if a.resume and os.path.exists(a.out):                # a later hold of the same run: objectives are appended
        with open(a.out) as f:
            res = json.load(f)
        res["plan"] = res.get("plan", "") + "+" + a.plan
    first_index = len(res["objectives"])
    if a.paired and not os.environ.get("PYTHONHASHSEED"):
        raise SystemExit("--paired needs a fixed PYTHONHASHSEED in the environment (string hashing orders sets)")
    lock: Any = contextlib.nullcontext()
    lease = None
    if not a.cpu and a.lease_hold_s > 0:
        # the runtime's own lease: held at most lease_hold_s at a time, released / re-acquired at a decision boundary
        from ..runtime.gpu_cycle import GpuLease
        lease = GpuLease(hold_s=float(a.lease_hold_s))
        lease.acquire()                                  # the agent is built under the lease
    elif not a.cpu and not a.no_lock:
        from ..nn.gpu import gpu_lock
        lock = gpu_lock(timeout_s=a.lock_timeout_s)
    t_start = time.time()
    with lock:
        res["lock_acquired_after_s"] = time.time() - t_start
        t_hold = time.time()
        agent = build_arm(a.arm, cfg, os.path.join(run_dir, "agent"), clock, generator)
        if generator:
            res["generator_info"] = agent.proposer.lm.info()
        ck = os.path.join(run_dir, "agent_checkpoint")
        if (a.continue_from or a.resume) and os.path.isdir(ck):
            agent.load(ck)
            res.setdefault("restored_from", []).append(ck)
            res["restore_report"] = getattr(agent, "restore_report", None)
        elif getattr(a, "init_from", ""):                # LL: arm E - acquired neural weights only (or a lifetime)
            res["init_from"] = agent.init_from(a.init_from, a.init_mode)
        res["agent_settings"] = {k: getattr(agent.settings, k) for k in (
            "selection_rule", "use_backbone", "proposer_samples", "proposer_k", "proposer_max_new_tokens",
            "proposer_memory_chars", "operator_requests", "novelty", "learning", "planner", "proposal_learning",
            "proposer_resources", "adapters")}
        res["learner_settings"] = {k: getattr(agent.learner.settings, k, None) for k in ("adapter_every",
                                                                                      "slow_batch_size")}
        res["agent_class"] = type(agent).__name__
        # paired (BB, G4L-6): neither the objective ids nor the computer's paths (both are in the prompts) carry
        # the arm's name, and every arm starts from the same blank computer state (arms run one after another)
        croot = os.path.join(root, f"computers_paired{a.tag}_s{a.seed}" if a.paired else
                             f"computers_{name}{a.tag}_s{a.seed}")
        if a.paired:
            import shutil
            shutil.rmtree(croot, ignore_errors=True)
        comp = Computers(croot, clock, ports=fixed_ports(a.port_base),
                         research={"task_path": a.research_task, "authorization": a.authorization,
                                   "operator_pub": a.operator_pub})
        try:
            for i, (fam, prob) in enumerate(_plan(a.plan), start=first_index):
                left = a.hold_s - (time.time() - t_hold) if lease is None else a.hold_s - (
                    time.time() - t_hold - float(lease.stats.get("waited_s_total", 0.0) or 0.0))
                if left < 120:
                    res["objectives"].append({"family": fam, "problem": prob, "skipped": "hold budget used up"})
                    continue
                oid = f"{'P' if a.paired else name}{'C' if a.continue_from else ''}{a.tag}-{fam}-{prob}-{a.seed}-{i}"
                nd = a.plan_decisions if fam in ("PLAN", "PLANWEB", "PLANDOC") else a.decisions
                wseed = 1000 * a.seed + i if fam in ("SW", "MECH", "WEBFACT") else a.seed
                if fam in ("MECH", "WEBFACT") and prob.isdigit():
                    wseed = int(prob)
                try:
                    odir = os.path.join(run_dir, f"obj{i:02d}{'c' if a.continue_from else ''}{a.tag}")
                    r = run_one(agent, comp, fam, prob, wseed, oid, odir, clock, max_decisions=nd, k=a.k,
                                budget_s=min(a.objective_s, left - 60), learn_budget_s=a.learn_budget_s,
                                lease=lease)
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
                                                           "seconds_per_decision", "error", "invalid")}, default=str),
                      flush=True)
            if not a.no_save:
                import shutil
                try:
                    tmp = ck + ".new"
                    shutil.rmtree(tmp, ignore_errors=True)
                    agent.save(tmp)
                    shutil.rmtree(ck, ignore_errors=True)
                    os.rename(tmp, ck)
                    res["saved"] = ck
                    res["warm_start_source"] = warm_start_layout(ck, os.path.join(run_dir, "agent"))
                except Exception as e:  # noqa: BLE001 — recorded
                    res["save_error"] = f"{type(e).__name__}: {e}"
        finally:
            comp.close()
            with contextlib.suppress(Exception):
                agent.close()
            if lease is not None:
                res["gpu_lease"] = lease.status()
                with contextlib.suppress(Exception):
                    lease.release()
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


def _decision0(obj_dir: str) -> Optional[Dict[str, Any]]:
    """The first decision record of one objective's run directory (``decisions.jsonl``), or None."""
    try:
        with open(os.path.join(obj_dir, "decisions.jsonl")) as f:
            for line in f:
                row = json.loads(line)
                d = ((row.get("data") or {}).get("decision")) if isinstance(row.get("data"), dict) else None
                if isinstance(d, dict):
                    return d
    except (OSError, ValueError):
        return None
    return None


def _strip_observation(prompt: str, prefixes: Sequence[str]) -> str:
    """The prompt with the observation-digest lines that start with one of ``prefixes`` removed (the lines an
    interface flag adds or removes), so arms that differ only by such a flag can be compared on everything else."""
    from ..predict.candidates import H_OBSERVATION
    lines = prompt.split("\n")
    for i, ln in enumerate(lines[:-1]):
        if ln.endswith(H_OBSERVATION):
            try:
                obs = json.loads(lines[i + 1])
            except ValueError:
                break
            kept = [x for x in str(obs).split("\n") if not x.startswith(tuple(prefixes))]
            lines[i + 1] = json.dumps("\n".join(kept), ensure_ascii=True)
            return "\n".join(lines)
    # the native format (native_format.native_messages): the digest is the last user turn, one plain line per
    # observation - its lines with those prefixes are dropped
    return "\n".join(ln for ln in lines if not ln.startswith(tuple(prefixes)))


def decision0_signature(d: Dict[str, Any], strip: Sequence[str] = ()) -> Dict[str, Any]:
    """What a paired comparison needs identical at decision 0: the proposer prompt (hash, size, tools in order)
    and the offered candidates (operation + arguments, in offer order). ``strip``: observation-line prefixes left
    out of the hash (needs the kept prompt, agent.keep_prompts)."""
    import hashlib
    g = ((d.get("diagnostics") or {}).get("generation")) or {}
    cands = [json.dumps([((c.get("action") or {}).get("operation")), (c.get("action") or {}).get("arguments")],
                        sort_keys=True, default=str) for c in (d.get("candidates") or [])]
    sha = g.get("prompt_sha256")
    if strip:
        p = g.get("prompt")
        sha = hashlib.sha256(_strip_observation(p, strip).encode()).hexdigest() if isinstance(p, str) else None
    return {"prompt_sha256": sha, "inputs_sha256": g.get("inputs_sha256"), "prompt_tokens": g.get("prompt_tokens"),
            "prompt_tools": g.get("prompt_tools"), "candidates": cands}


def pair_check(paths: Sequence[str], *, inputs_only: bool = False, strip: Sequence[str] = ()) -> Dict[str, Any]:
    """Decision-0 identity across result files of ``cmd_run``, objective by objective (by position in the plan).
    ``ok`` only when every compared objective has the same prompt hash (and, unless ``inputs_only``, the same
    candidates), the same PYTHONHASHSEED (set) and the same ports in every file."""
    runs = []
    for p in paths:
        with open(p) as f:
            runs.append(json.load(f))
    out: Dict[str, Any] = {"files": list(paths), "objectives": [], "problems": []}
    seeds = {r.get("python_hash_seed", "") for r in runs}
    if len(seeds) != 1 or "" in seeds:
        out["problems"].append(f"PYTHONHASHSEED differs or unset: {sorted(seeds)}")
    ports = {json.dumps(r.get("ports"), sort_keys=True) for r in runs}
    if len(ports) != 1:
        out["problems"].append(f"ports differ: {sorted(ports)}")
    n = min(len(r.get("objectives", [])) for r in runs)
    for i in range(n):
        objs = [r["objectives"][i] for r in runs]
        fams = {f"{o.get('family')}:{o.get('problem')}" for o in objs}
        row: Dict[str, Any] = {"index": i, "objective": sorted(fams)}
        if len(fams) != 1:
            row["problem"] = "different objectives"
        sigs = []
        for r, o in zip(runs, objs):
            d = _decision0(os.path.join(r["run_dir"], f"obj{i:02d}")) if "error" not in o else None
            sigs.append(decision0_signature(d, strip) if d else None)
        if any(x is None for x in sigs):
            row["problem"] = "no decision-0 record"
        else:
            # with strip the stripped prompt is compared (the inputs hash covers the digest lines a flag changes)
            key = "inputs_sha256" if inputs_only and not strip and all(x.get("inputs_sha256") for x in sigs) \
                else "prompt_sha256"
            row["compared"] = key                 # frozen generators in different prompt formats: the inputs
            row["prompt_identical"] = len({x[key] for x in sigs}) == 1 and bool(sigs[0][key])
            row["prompt_sha256"] = [x["prompt_sha256"][:12] if x["prompt_sha256"] else None for x in sigs]
            row["candidates_identical"] = len({json.dumps(x["candidates"]) for x in sigs}) == 1
            row["n_candidates"] = [len(x["candidates"]) for x in sigs]
            if not row["prompt_identical"]:
                row["problem"] = "decision-0 prompts differ"
            elif not inputs_only and not row["candidates_identical"]:
                row["problem"] = "decision-0 candidates differ"
        if row.get("problem"):
            out["problems"].append(f"objective {i} {sorted(fams)}: {row['problem']}")
        out["objectives"].append(row)
    out["ok"] = not out["problems"] and n > 0
    return out


def cmd_pair_check(a: argparse.Namespace) -> int:
    rep = pair_check(a.paths, inputs_only=a.inputs_only,
                     strip=[x for x in (a.strip or "").split(",") if x])
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))
    return 0 if rep["ok"] else 1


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
    s.add_argument("--config", default="", help="configuration file instead of configs/cam_live.yaml (e.g. "
                   "configs/ornith_live.yaml: the live configuration a later live run warm-starts from)")
    s.add_argument("--port-base", dest="port_base", type=int, default=18480,
                   help="fixed ports of the MECH / WEBFACT / CU services (offsets PORT_OFFSETS); 0 = any free port")
    s.add_argument("--lease-hold-s", dest="lease_hold_s", type=float, default=0.0,
                   help="> 0: the runtime's GPU lease (held at most this long, released at a decision boundary)")
    s.add_argument("--paired", action="store_true", help="refuse to run without a fixed PYTHONHASHSEED")
    s.add_argument("--init-from", dest="init_from", default="",
                   help="LL: start the agent from a checkpoint / weights-only export (arm E: --init-mode weights)")
    s.add_argument("--init-mode", dest="init_mode", choices=("weights", "lifetime"), default="weights")
    s.add_argument("--research-task", dest="research_task", default="", help="RESEARCH: the live read-only task file")
    s.add_argument("--authorization", default="", help="RESEARCH: the operator's signed authorization record")
    s.add_argument("--operator-pub", dest="operator_pub", default="", help="RESEARCH: the operator's public key")
    s.add_argument("--generator", default="", help="arm A: REPO@REVISION of another frozen model (eval.frozen)")
    s.add_argument("--gen-format", dest="gen_format", choices=("native", "cam"), default="native")
    s.add_argument("--gen-think", dest="gen_think", type=int, default=0, help="reasoning token budget (0 = off)")
    s.add_argument("--gen-tokens", dest="gen_tokens", type=int, default=384, help="answer token budget")
    s.add_argument("--gen-remote-code", dest="gen_remote_code", action="store_true",
                   help="the model's own code from its pinned, reviewed local snapshot")
    s.set_defaults(fn=cmd_run)
    pc = sub.add_parser("pair-check", help="assert identical decision-0 records across arms (BB, G4L-6)")
    pc.add_argument("paths", nargs="+")
    pc.add_argument("--inputs-only", dest="inputs_only", action="store_true",
                    help="compare the decision-0 prompt only (arms whose generators differ by design)")
    pc.add_argument("--strip", default="", help="comma-separated observation-line prefixes left out of the prompt "
                                                 "hash (lines an interface flag adds or removes)")
    pc.add_argument("--out", default="")
    pc.set_defaults(fn=cmd_pair_check)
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

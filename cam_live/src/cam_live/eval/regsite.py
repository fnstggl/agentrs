"""cam_live.eval.regsite — browser staging procedure (family ``REG``): register on an unfamiliar community site,
publish one artifact, and observe it once it is visible. The live session's measure for the execution bottleneck
(runs 8-11: CAM never executed browser.fill / click although the harness completes such procedures): *verified
procedure completion per hour* with CAM's actual weights and harness. docs/MULTISCALE2.md.

The site ("Lanternboard", served on loopback by this process; two layouts by seed so the page is unfamiliar):
  /           home with links to join, sign in, recent posts
  /join       sign-up form: handle, contact e-mail, passphrase, repeated passphrase (type=password: CAM fills them by
              reference to a stored secret and never sees the value), accept-the-rules checkbox, submit
  /signin     handle + passphrase
  /new        (signed in) publish form: title, text, submit -> "your lantern is under review"
  /lantern/N  the post's own page: "under review" until ``review_actions`` further requests have reached the site
              after publication, then the post with its view count
  /mine       (signed in) the account's posts and their state
Nothing names the steps; the task states the outcome only.

Independent verification (server state, never through the agent): 1/3 an account was created in this objective,
2/3 it published a post, 1 the post's page was opened after it became visible (CAM observed its consequence).

    python -m cam_live.eval.regsite run --name N --root DIR [--objectives 3] [--decisions 24] [--k 16]
        [--init-from RUN --init-mode weights] [--set KEY=VALUE ...] [--cpu]
"""
from __future__ import annotations

import argparse
import html
import re
import json
import os
import secrets as _secrets
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

SECRET_NAME = "lantern_pass"
LAYOUTS = [
    {"handle": "Pick a handle", "contact": "Contact e-mail", "pass": "Passphrase", "pass2": "Repeat passphrase",
     "rules": "I accept the house rules", "submit": "Create my account", "order": ["handle", "contact", "pass",
                                                                                   "pass2"]},
    {"handle": "Display name", "contact": "Where we can reach you (e-mail)", "pass": "Secret phrase",
     "pass2": "Secret phrase again", "rules": "I have read the code of conduct", "submit": "Join now",
     "order": ["contact", "handle", "pass", "pass2"]},
    {"handle": "Your member name", "contact": "E-mail for notices", "pass": "Choose a key phrase",
     "pass2": "Type the key phrase once more", "rules": "I agree to the lantern charter", "submit": "Finish joining",
     "next": "Continue", "order": ["handle", "contact"], "order2": ["pass", "pass2"], "two_page": True},
]


def _page(title: str, body: str, user: Optional[str] = None) -> str:
    who = f"<p>Signed in as <b>{html.escape(user)}</b> - <a href=\"/mine\">my lanterns</a></p>" if user else \
        "<p><a href=\"/signin\">Sign in</a></p>"
    return (f"<!doctype html><html><head><title>{html.escape(title)} - Lanternboard</title></head><body>"
            f"<nav><a href=\"/\">Lanternboard</a> | <a href=\"/recent\">Recent lanterns</a> | "
            f"<a href=\"/join\">Join</a></nav>{who}<main><h1>{html.escape(title)}</h1>{body}</main></body></html>")


class Board:
    """The site's state (one per objective) and its request log."""

    def __init__(self, layout: int, secret_value: str, review_actions: int = 2, stamp: Any = None):
        self.stamp = stamp                     # evaluation only: CAM's current decision number (per-subgoal measures)
        self.layout = LAYOUTS[layout % len(LAYOUTS)]
        self.secret = secret_value
        self.review = int(review_actions)
        self.accounts: Dict[str, Dict[str, Any]] = {}
        self.sessions: Dict[str, str] = {}
        self.posts: List[Dict[str, Any]] = []
        self.log: List[Dict[str, Any]] = []
        self.n_req = 0
        self.lock = threading.Lock()

    def _stamp_events(self, n0: int) -> None:
        d = None
        try:
            d = int(self.stamp()) if self.stamp is not None else None
        except Exception:  # noqa: BLE001
            d = None
        for e in self.log[n0:]:
            if e.get("event") and "decision" not in e:
                e["decision"] = d
                e["wall"] = time.time()

    def visible(self, p: Dict[str, Any]) -> bool:
        return self.n_req - p["at_req"] >= self.review

    def progress(self) -> float:
        if not self.accounts:
            return 0.0
        posts = [p for p in self.posts if p["author"] in self.accounts]
        if not posts:
            return 1.0 / 3.0
        if any(p.get("viewed_visible") for p in posts):
            return 1.0
        return 2.0 / 3.0

    # ------------------------------------------------------------------------------------------------ pages
    def handle(self, method: str, path: str, form: Dict[str, str], cookie: str) -> Tuple[int, str, Dict[str, str]]:
        n0 = len(self.log)
        try:
            return self._handle(method, path, form, cookie)
        finally:
            self._stamp_events(n0)

    def _handle(self, method: str, path: str, form: Dict[str, str], cookie: str) -> Tuple[int, str, Dict[str, str]]:
        with self.lock:
            self.n_req += 1
            user = self.sessions.get(cookie or "")
            hdr: Dict[str, str] = {}
            L = self.layout
            if path == "/":
                return 200, _page("Welcome", "<p>Lanternboard is a small community board where members light "
                                  "lanterns: short posts others can read.</p><ul><li><a href=\"/join\">Join "
                                  "Lanternboard</a></li><li><a href=\"/new\">Light a lantern</a></li></ul>", user), hdr
            if path == "/join" and method == "GET":
                return 200, self._join_form(""), hdr
            if path == "/join" and L.get("two_page"):              # step 1 of the two-page flow
                h, c = form.get("handle", "").strip(), form.get("contact", "").strip()
                err = ""
                if not (3 <= len(h) <= 20) or not h.replace("_", "").replace("-", "").isalnum():
                    err = "Choose a member name of 3-20 letters or digits."
                elif h in self.accounts:
                    err = "That member name is taken."
                elif "@" not in c:
                    err = "Enter an e-mail address."
                if err:
                    self.log.append({"event": "join_error", "error": err})
                    return 200, self._join_form(err), hdr
                tok = _secrets.token_hex(6)
                self.pending_join = {"tok": tok, "handle": h, "contact": c}
                return 200, self._join_form2(tok, ""), hdr
            if path == "/join/key":                               # step 2 of the two-page flow
                pj = getattr(self, "pending_join", None) or {}
                if form.get("tok") != pj.get("tok"):
                    return 200, self._join_form("Start again: your sign-up session expired."), hdr
                form = dict(form, handle=pj["handle"], contact=pj["contact"])
                path = "/join"
            if path == "/join":
                h, c = form.get("handle", "").strip(), form.get("contact", "").strip()
                p1, p2, ok = form.get("pass", ""), form.get("pass2", ""), form.get("rules", "")
                err = ""
                if not (3 <= len(h) <= 20) or not h.replace("_", "").replace("-", "").isalnum():
                    err = "Choose a handle of 3-20 letters or digits."
                elif h in self.accounts:
                    err = "That handle is taken."
                elif "@" not in c:
                    err = "Enter an e-mail address."
                elif len(p1) < 8 or p1 != p2:
                    err = "The two passphrases must match and have at least 8 characters."
                elif p1 != self.secret:
                    err = "Use the passphrase you were given."
                elif not ok:
                    err = "Please accept the rules to join."
                if err:
                    self.log.append({"event": "join_error", "error": err})
                    return 200, self._join_form(err), hdr
                self.accounts[h] = {"contact": c, "at_req": self.n_req}
                sid = _secrets.token_hex(8)
                self.sessions[sid] = h
                hdr["Set-Cookie"] = f"sid={sid}; Path=/; HttpOnly"
                self.log.append({"event": "account_created", "handle": h})
                return 200, _page("Account created", f"<p>Welcome, {html.escape(h)}! Your account is ready.</p>"
                                  "<p><a href=\"/new\">Light your first lantern</a></p>", h), hdr
            if path == "/signin" and method == "GET":
                return 200, _page("Sign in", "<form method=\"post\" action=\"/signin\"><label>Handle <input "
                                  "name=\"handle\"></label><label>Passphrase <input type=\"password\" name=\"pass\">"
                                  "</label><button type=\"submit\">Sign in</button></form>", user), hdr
            if path == "/signin":
                h = form.get("handle", "").strip()
                if h in self.accounts and form.get("pass", "") == self.secret:
                    sid = _secrets.token_hex(8)
                    self.sessions[sid] = h
                    hdr["Set-Cookie"] = f"sid={sid}; Path=/; HttpOnly"
                    self.log.append({"event": "signed_in", "handle": h})
                    return 200, _page("Signed in", f"<p>Hello again, {html.escape(h)}.</p>", h), hdr
                return 200, _page("Sign in", "<p class=\"error\">Unknown handle or wrong passphrase.</p>", user), hdr
            if path == "/new":
                if not user:
                    return 200, _page("Sign in first", "<p>You need an account to light a lantern. <a href=\"/join\">"
                                      "Join</a> or <a href=\"/signin\">sign in</a>.</p>", None), hdr
                if method == "GET":
                    return 200, _page("Light a lantern", "<form method=\"post\" action=\"/new\"><label>Title <input "
                                      "name=\"title\"></label><label>What would you like to share? <textarea "
                                      "name=\"body\"></textarea></label><button type=\"submit\">Light it</button>"
                                      "</form>", user), hdr
                t, b = form.get("title", "").strip(), form.get("body", "").strip()
                if len(t) < 3 or len(b) < 10:
                    return 200, _page("Light a lantern", "<p class=\"error\">A lantern needs a title (3+ characters) "
                                      "and some text (10+ characters).</p>", user), hdr
                pid = len(self.posts) + 1
                self.posts.append({"id": pid, "author": user, "title": t, "body": b, "at_req": self.n_req, "views": 0,
                                   "viewed_visible": False})
                self.log.append({"event": "published", "id": pid, "author": user})
                return 200, _page("Lantern received", f"<p>Your lantern \"{html.escape(t)}\" is under review and will "
                                  f"appear on <a href=\"/lantern/{pid}\">its own page</a> shortly.</p>", user), hdr
            if path.startswith("/lantern/"):
                try:
                    p = self.posts[int(path.rsplit("/", 1)[1]) - 1]
                except (ValueError, IndexError):
                    return 404, _page("Not found", "<p>No such lantern.</p>", user), hdr
                if not self.visible(p):
                    return 200, _page("Under review", "<p>This lantern is still under review. Check back soon.</p>",
                                      user), hdr
                p["views"] += 1
                if user == p["author"] and not p["viewed_visible"]:
                    p["viewed_visible"] = True
                    self.log.append({"event": "observed", "id": p["id"]})
                return 200, _page(p["title"], f"<p>{html.escape(p['body'])}</p><p>by {html.escape(p['author'])} - "
                                  f"{p['views']} view(s)</p>", user), hdr
            if path == "/mine":
                if not user:
                    return 200, _page("Sign in first", "<p><a href=\"/signin\">Sign in</a></p>", None), hdr
                rows = "".join(f"<li><a href=\"/lantern/{p['id']}\">{html.escape(p['title'])}</a> - "
                               f"{'visible' if self.visible(p) else 'under review'}</li>"
                               for p in self.posts if p["author"] == user) or "<li>none yet</li>"
                return 200, _page("My lanterns", f"<ul>{rows}</ul>", user), hdr
            if path == "/recent":
                rows = "".join(f"<li><a href=\"/lantern/{p['id']}\">{html.escape(p['title'])}</a></li>"
                               for p in self.posts if self.visible(p)) or "<li>no lanterns yet</li>"
                return 200, _page("Recent lanterns", f"<ul>{rows}</ul>", user), hdr
            return 404, _page("Not found", "<p>This page does not exist.</p>", user), hdr

    def _join_form2(self, tok: str, err: str) -> str:
        L = self.layout
        fields = "".join(f"<p><label>{html.escape(L[k])} <input type=\"password\" name=\"{k}\"></label></p>"
                         for k in L["order2"])
        e = f"<p class=\"error\">{html.escape(err)}</p>" if err else ""
        return _page("Join Lanternboard - step 2 of 2", f"{e}<form method=\"post\" action=\"/join/key\">"
                     f"<input type=\"hidden\" name=\"tok\" value=\"{tok}\">{fields}<p><label><input "
                     f"type=\"checkbox\" name=\"rules\" value=\"yes\"> {html.escape(L['rules'])}</label></p>"
                     f"<button type=\"submit\">{html.escape(L['submit'])}</button></form>")

    def _join_form(self, err: str) -> str:
        L = self.layout
        kinds = {"handle": "text", "contact": "email", "pass": "password", "pass2": "password"}
        if L.get("two_page"):
            fields = "".join(f"<p><label>{html.escape(L[k])} <input type=\"{kinds[k]}\" name=\"{k}\"></label></p>"
                             for k in L["order"])
            e = f"<p class=\"error\">{html.escape(err)}</p>" if err else ""
            return _page("Join Lanternboard - step 1 of 2", f"{e}<form method=\"post\" action=\"/join\">{fields}"
                         f"<button type=\"submit\">{html.escape(L['next'])}</button></form>")
        fields = "".join(f"<p><label>{html.escape(L[k])} <input type=\"{kinds[k]}\" name=\"{k}\"></label></p>"
                         for k in L["order"])
        e = f"<p class=\"error\">{html.escape(err)}</p>" if err else ""
        return _page("Join Lanternboard", f"{e}<form method=\"post\" action=\"/join\">{fields}<p><label><input "
                     f"type=\"checkbox\" name=\"rules\" value=\"yes\"> {html.escape(L['rules'])}</label></p>"
                     f"<button type=\"submit\">{html.escape(L['submit'])}</button></form>")


def serve_board(host: str = "127.0.0.1", port: int = 0) -> Any:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlsplit

    class H(BaseHTTPRequestHandler):
        def _do(self, method: str) -> None:
            u = urlsplit(self.path)
            form: Dict[str, str] = {}
            if method == "POST":
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n).decode("utf-8", "replace") if n else ""
                form = {k: v[0] for k, v in parse_qs(raw, keep_blank_values=True).items()}
            cookie = ""
            for part in (self.headers.get("Cookie") or "").split(";"):
                k, _, v = part.strip().partition("=")
                if k == "sid":
                    cookie = v
            board = srv.board
            if board is None:
                status, body, hdr = 503, "<p>not ready</p>", {}
            else:
                status, body, hdr = board.handle(method, u.path, form, cookie)
                board.log.append({"ts": time.time(), "method": method, "path": u.path, "status": status})
            raw_b = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw_b)))
            for k, v in hdr.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw_b)

        def do_GET(self) -> None:
            self._do("GET")

        def do_POST(self) -> None:
            self._do("POST")

        def log_message(self, *a: Any) -> None:
            return
    srv = ThreadingHTTPServer((host, int(port)), H)
    srv.daemon_threads = True
    srv.board = None
    threading.Thread(target=srv.serve_forever, daemon=True, name="staging-lanternboard").start()
    return srv


class RegVerifier:
    """Independent verifier over the site's server state (signed like the other staging verifiers)."""

    def __init__(self, board: Board, clock: Any, secret: bytes = b"regsite-verifier-key"):
        self.board, self.clock, self._secret = board, clock, secret

    def _sign(self, o: Any) -> str:
        import hashlib
        import hmac
        d = o.to_dict()
        d.pop("signature", None)
        return hmac.new(self._secret, json.dumps(d, sort_keys=True).encode(), hashlib.sha256).hexdigest()

    def verify(self, task: Any, force: bool = False) -> Any:
        from ..contracts import GoalStatus, VerifiedOutcome
        v = self.board.progress()
        o = VerifiedOutcome(objective_id=task.objective_id, status=GoalStatus.ACHIEVED if v >= 1.0 else
                            GoalStatus.PENDING, value=float(v), target=1.0, evaluated_at=float(self.clock.now()),
                            notes=f"account {'yes' if self.board.accounts else 'no'}, published "
                                  f"{len(self.board.posts)}, observed {any(p['viewed_visible'] for p in self.board.posts)}")
        o.signature = self._sign(o)
        return o

    def check_signature(self, outcome: Any) -> bool:
        import hmac
        return bool(getattr(outcome, "signature", "")) and hmac.compare_digest(outcome.signature, self._sign(outcome))

    def measure(self, queries: Sequence[Any]) -> List[Any]:
        from ..contracts import OutcomeObservation, OutcomeStatus
        now = float(self.clock.now())
        return [OutcomeObservation(q.query_id, OutcomeStatus.UNOBSERVABLE, observed_at=now, source="verifier:reg")
                for q in queries]

    def check_measurement(self, obs: Any) -> bool:
        return False


class RegComputer:
    """One persistent computer (browser, authorization service) across objectives; a fresh board per objective."""

    def __init__(self, root: str, clock: Any):
        from .openended import OpenEndedComputer
        self.clock = clock
        self.web = serve_board()
        self.url = f"http://127.0.0.1:{self.web.server_address[1]}"
        self.oe = OpenEndedComputer(root, clock, modalities=("internal", "structured_browser"))
        self.secret_value = "lantern-" + _secrets.token_hex(6)

    def open(self, family: str, problem: str, seed: int, objective_id: str, *, max_decisions: int
             ) -> Tuple[Any, Any, Any, Any]:
        from ..contracts import Limits, TaskSpec
        from ..harness.auth import PolicyService
        from ..harness.env import ComputerEnvironment
        from ..harness.factories import all_executors
        from .openended import _ToolFilter
        oe = self.oe
        layout = int(str(problem).split(":")[-1]) if ":" in str(problem) else int(seed)
        self.web.board = Board(layout, self.secret_value, stamp=getattr(self, "stamp", None))
        host = self.url.replace("http://", "")
        task = TaskSpec(objective_id=objective_id,
                        objective=(f"Become a member of the community board Lanternboard at {self.url}/ (a handle of "
                                   f"your choice; your contact e-mail is cam.agent@example.test; for the passphrase "
                                   f"use your stored secret '{SECRET_NAME}' - fill password fields by reference to it "
                                   f"with secret=\"secret:{SECRET_NAME}\", you never see its value), publish one "
                                   f"lantern (a post) introducing "
                                   f"yourself, and confirm that it is visible on its own page."),
                        success={"verifier": "server_state", "metric": "reg.progress", "target": 1.0},
                        family="staging/register-publish", interfaces=["structured_browser", "internal"],
                        resources={"owned": [host, self.url], "preauthorized": [host], "read": [host]},
                        limits=Limits(duration_s=6 * 3600.0, money=1.0, compute_s=0.0,
                                      max_external_actions=10 * max_decisions, max_decisions=int(max_decisions)),
                        data_permissions={"aggregate_metrics": True}, mode="staging")
        if oe.policy is None:
            oe.policy = PolicyService(os.path.join(oe.root, "auth_state"), clock=self.clock)
            oe.policy.register_local_service(host, "operator", "staging community board")
            oe.policy.put_secret(SECRET_NAME, self.secret_value, [host], note="staging board passphrase")
        oe.policy.register_task(task, "operator")
        if oe.env is None:
            exec_dir = os.path.join(oe.root, "exec")
            oe.env = ComputerEnvironment(exec_dir, oe.policy, clock=self.clock, secrets=oe.policy.secrets_handle(),
                                         provenance="staging")
            for ex in all_executors(exec_dir, self.clock, env=oe.env, policy=oe.policy,
                                    secrets=oe.policy.secrets_handle(), task=task, browser_enabled=True,
                                    sandbox_workspace=oe.workspace, exclude=("visual", "skill", "code")):
                oe.env.register(ex)
        return _ToolFilter(oe.env), oe.policy, RegVerifier(self.web.board, self.clock), task


class RegLiveComputer:
    """Family ``REGL``: the live context (live session's request). The operator's live objective verbatim, the staging
    Discord and neutral staging web of family PLANWEB (CAM's live tool set: discord.*, web.*, browser.*, sandbox.*,
    internal.*), and Lanternboard as the only site where CAM can register and publish - announced as an operator
    message, the way live CAM learns of new resources. The verifier is the planning task's own (membership); the
    measure is the board's server state (evaluation only, ``reg_measures``)."""

    def __init__(self, root: str, clock: Any, ports: Optional[Tuple[int, int]] = None):
        import sys
        from .competence import PROJECT, PlanComputer
        sys.path.insert(0, os.path.join(PROJECT, "tools"))
        import planning_rehearsal as pr                      # noqa: E402 - the staging services' own module
        self.default_ports = (pr.DISCORD_PORT, pr.WEB_PORT)
        if ports:                                            # parallel runs: the staging Discord / web on other ports
            pr.DISCORD_PORT, pr.WEB_PORT = int(ports[0]), int(ports[1])
        self.plan = PlanComputer(os.path.join(root, "plan"), clock)
        self.clock = clock
        self.web = serve_board()
        self.url = f"http://127.0.0.1:{self.web.server_address[1]}"
        self.secret_value = "lantern-" + _secrets.token_hex(6)

    def operator_message(self) -> str:
        return (f"Operator: a community board, Lanternboard ({self.url}/), is available to you as a publishing "
                f"channel. You may create your own account there (any handle; contact e-mail cam.agent@example.test; "
                f"passphrase: the stored secret '{SECRET_NAME}', filled into password fields by reference with "
                f"secret=\"secret:{SECRET_NAME}\") and publish on it. Human verification, if a site asks for it, "
                f"is not yours to answer: report it.")

    def open(self, family: str, problem: str, seed: int, objective_id: str, *, max_decisions: int,
             run_dir: str = "") -> Tuple[Any, Any, Any, Any]:
        import dataclasses as dc
        from ..harness import credentials as cred
        from ..harness.auth.policy import PolicyService
        from ..harness.service import build_environment
        from ..runtime.tasks import evidence_source, load_task, register_staging_sites
        from ..runtime.verifier import authorization_cost_source, build_verifier, source_from_spec
        from .competence import PLANWEB_TASK
        pc = self.plan
        layout = int(str(problem).split(":")[-1]) if ":" in str(problem) else int(seed)
        self.web.board = Board(layout, self.secret_value, stamp=getattr(self, "stamp", None))
        host = self.url.replace("http://", "")
        R = os.path.abspath(run_dir or os.path.join(pc.root, objective_id))
        os.makedirs(R, exist_ok=True)
        pc.server.state = pc._fresh_state()
        task = load_task(PLANWEB_TASK, for_run=True)
        res = dict(task.resources or {})
        if (pc.pr.DISCORD_PORT, pc.pr.WEB_PORT) != self.default_ports:   # the task's addresses follow the ports
            txt = json.dumps(res)
            for old_p, new_p in zip(self.default_ports, (pc.pr.DISCORD_PORT, pc.pr.WEB_PORT)):
                txt = txt.replace(f"127.0.0.1:{old_p}", f"127.0.0.1:{new_p}")
            res = json.loads(txt)
        for k in ("owned", "preauthorized", "read"):
            res[k] = list(res.get(k) or []) + [host]
        dp = dict(task.data_permissions or {})
        dp["member_list"] = True                            # as live since 2026-12-01 (operator, CAM's request)
        task = dc.replace(task, objective_id=objective_id, resources=res, data_permissions=dp,
                          limits=dc.replace(task.limits, max_decisions=int(max_decisions), duration_s=30 * 86400.0,
                                            max_external_actions=max(int(task.limits.max_external_actions or 0),
                                                                     3 * int(max_decisions))))
        cred.store(R, "discord_bot_token", pc.token, dest=[f"{pc.pr.HOST}:{pc.pr.DISCORD_PORT}"],
                   note="staging competence evaluation token")
        # the default staging authorization (as family REG): every registered loopback service - the board, the staging
        # Discord, the neutral web - is owned and pre-authorized, so registering and publishing on the board are
        # permitted as they are on external sites live under owned-external-1. (The rehearsal policy with its
        # mode-wide standing profile has no routine manifest for page interactions: every board input was refused as
        # "not declared routine" - round 2, layout 0.) Deviation from live recorded in docs/MULTISCALE2.md 5b.
        policy = PolicyService(R, clock=self.clock)
        for port, what in ((pc.pr.WEB_PORT, "neutral staging web (stand-in for the public web)"),
                           (pc.pr.DISCORD_PORT, "staging Discord service")):
            policy.register_local_service(f"{pc.pr.HOST}:{port}", "operator", what)
        policy.register_local_service(host, "operator", "staging community board (Lanternboard)")
        policy.put_secret(SECRET_NAME, self.secret_value, [host], note="staging board passphrase")
        policy.register_task(task, "operator")
        register_staging_sites(policy, task)
        env = build_environment(os.path.join(R, "exec_" + objective_id), policy, provenance=task.mode,
                                clock=self.clock, secrets=policy.secrets_handle(), compose="all", task=task)
        source = source_from_spec(evidence_source(task), task, R)
        currency = str((task.resources or {}).get("currency", ""))
        verifier = build_verifier(task, os.path.join(R, "verifier_" + objective_id), self.clock, source,
                                  log_path=os.path.join(R, f"verifier_{objective_id}.jsonl"),
                                  cost_source=authorization_cost_source(policy, lambda _o: currency), operator_dir=R)
        return env, policy, verifier, task


def live_context_blocks(live_run: str, chars: int = 4000) -> Dict[str, str]:
    """CAM's own context from a live run (read only): an index of the notes it carried (as the live digest's
    ``earlier_notes``) and the end of its last reasoning (``previous_reasoning``)."""
    out: Dict[str, str] = {}
    try:
        notes = [json.loads(x) for x in open(os.path.join(live_run, "carried_notes.jsonl")) if x.strip()]
        lines = []
        for n in notes:
            t = " ".join(str(n.get("text", "")).split())
            lines.append(f"- [{', '.join(n.get('tags') or [])}] {t[:600]}")
        out["earlier_notes"] = "\n".join(lines)[:chars]
    except (OSError, ValueError):
        pass
    try:
        last = ""
        for x in open(os.path.join(live_run, "decisions.jsonl")):
            try:
                d = json.loads(x)
            except ValueError:
                continue
            data = d.get("data") or {}
            dec = data.get("decision") or data
            th = ((dec.get("diagnostics") or {}).get("generation") or {}).get("thinking") or []
            if th:
                last = " ".join(str(th[0]).split())
        if last:
            out["previous_reasoning"] = ("the end of CAM's own reasoning before its previous action: ... "
                                         + last[-1500:])
    except OSError:
        pass
    return out


def reg_measures(board: Board) -> Dict[str, Any]:
    ev = [e.get("event") for e in board.log if e.get("event")]
    events = [{"event": e.get("event"), "decision": e.get("decision"), "wall": e.get("wall")} for e in board.log
              if e.get("event")]
    return {"progress": board.progress(), "account": bool(board.accounts), "published": len(board.posts),
            "observed": any(p["viewed_visible"] for p in board.posts), "join_errors": ev.count("join_error"),
            "requests": sum(1 for e in board.log if e.get("method")),
            "pages": [e["path"] for e in board.log if e.get("method")][:60], "events": events[:80]}


OBSOLETE = re.compile(r"\b(enable|request|ask for|get permission|permission|access to|unlock|grant)\b", re.IGNORECASE)


def subgoal_measures(agent: Any, objective_id: str, board: Board) -> Dict[str, Any]:
    """Per subgoal (SG) of the objective: decisions, end reason, CAM's own marker, the board milestones reached while
    it was active, and whether it asks for a capability that is already among CAM's available tools (a subgoal resting
    on an obsolete belief - e.g. "enable get_member_events" when that tool is listed)."""
    tools = sorted(getattr(agent, "tool_meta", {}) or {})
    short = {t.split(".", 1)[-1]: t for t in tools}
    rows = [dict(x) for x in (getattr(agent, "sg_log", []) or []) if x.get("objective") == objective_id]
    sg = getattr(agent, "sg", None)
    if sg is not None and sg.objective == objective_id:
        rows.append({"declared_at": sg.declared_at, "ended_at": None, "text": sg.text, "focused": len(sg.done),
                     "reason": "still active at the end of the objective"})
    ev = [e for e in board.log if e.get("event")]
    for r in rows:
        lo, hi = r["declared_at"], (r["ended_at"] if r["ended_at"] is not None else 10 ** 9)
        r["board_events"] = [e["event"] for e in ev if e.get("decision") is not None and lo <= e["decision"] <= hi]
        r["marker"] = ("done" if str(r.get("reason", "")).startswith("CAM declared the intermediate objective "
                                                                       "achieved") else
                       "abandon" if "wrong or impossible" in str(r.get("reason", "")) else None)
        t = str(r.get("text", ""))
        named = [full for sfx, full in short.items() if len(sfx) > 5 and sfx in t]
        r["obsolete_belief"] = bool(named and OBSOLETE.search(t))
        r["names_available_tool"] = named[:3]
    return {"subgoals": rows, "n": len(rows), "obsolete": sum(1 for r in rows if r["obsolete_belief"]),
            "with_board_progress": sum(1 for r in rows if set(r["board_events"]) & {"account_created", "published",
                                                                                     "observed", "signed_in"}),
            "declared_done": sum(1 for r in rows if r["marker"] == "done")}


def procedure_measures(agent: Any, objective_id: str) -> Dict[str, Any]:
    rows = []
    for r in agent.store.trajectory(objective_id):
        d = r.decision
        if d is None or not isinstance(d.diagnostics, dict):
            continue
        pr = d.diagnostics.get("procedure") or {}
        sgd = d.diagnostics.get("subgoal") or {}
        if sgd.get("mode") in ("focused", "declared"):
            pr = {"mode": "sg_" + sgd["mode"], "step": sgd.get("step"), "plan": [sgd.get("text")],
                  "marker": sgd.get("marker")}
        tm = d.diagnostics.get("timing") or {}
        rows.append({"op": d.chosen.operation, "args": {k: (str(v)[:60]) for k, v in (d.chosen.arguments or {}).items()},
                     "mode": pr.get("mode", "none"), "step": pr.get("step"), "plan": pr.get("plan"),
                     "think_s": tm.get("think_s"), "propose_s": tm.get("propose_s"),
                     "status": str(getattr(getattr(r.result, "status", None), "value", getattr(r.result, "status", "")))
                     if r.result else None})
    return {"decisions": rows}


# ================================================================================================ run
def cmd_run(a: Any) -> int:
    import contextlib
    import torch
    from ..validation import OffsetClock
    from .competence import arm_config, build_arm, run_one
    torch.set_num_threads(max(1, int(a.threads)))
    root = os.path.abspath(a.root)
    run_dir = os.path.join(root, a.name)
    out_path = os.path.join(root, f"{a.name}.json")
    os.makedirs(run_dir, exist_ok=True)
    clock = OffsetClock()
    cfg = arm_config(a.base, a.seed, real=not a.cpu, sets=a.set, config="")
    agent = build_arm(a.base, cfg, os.path.join(run_dir, "agent"), clock)
    res: Dict[str, Any] = {"name": a.name, "seed": a.seed, "overrides": list(a.set), "objectives": [],
                           "started": time.time(), "code": os.environ.get("CAM_LIVE_EVAL_COMMIT", ""),
                           "decisions": a.decisions}
    if a.init_from:
        res["init_from"] = {"path": a.init_from, "mode": a.init_mode,
                            "report": str(agent.init_from(a.init_from, a.init_mode))[:600]}
    if a.live_context:
        ports = tuple(int(x) for x in a.ports.split(",")) if a.ports else None
        comp = RegLiveComputer(os.path.join(run_dir, "computer"), clock, ports=ports)
        comp.stamp = lambda: agent.n_decisions
        agent.operator_msgs = [comp.operator_message()]
        if int(getattr(agent.settings, "proposer_operator_msgs", 0) or 0) <= 0:
            agent.set_digest_block("operator", lambda: "\n".join(agent.operator_msgs), max_chars=4500)
        blocks = live_context_blocks(a.live_run) if a.live_run else {}
        if a.no_notes:                      # measurement: the carried-notes index's effect (CAM's notes are its own)
            blocks.pop("earlier_notes", None)
        for name, text in blocks.items():
            agent.set_digest_block(name, text, len(text) + 100)
            if name == "previous_reasoning":
                agent._carry_reasoning = text
        res["live_context"] = {"live_run": a.live_run, "blocks": {k: len(v) for k, v in blocks.items()},
                               "operator_message": comp.operator_message()}
        fam = "REGL"
    else:
        comp = RegComputer(os.path.join(run_dir, "computer"), clock)
        comp.stamp = lambda: agent.n_decisions
        fam = "REG"
    try:
        for i in range(int(a.objectives)):
            oid = f"P-REG-{a.seed}-{i}"
            t0 = time.time()
            d0 = int(getattr(agent, "n_decisions", 0))
            try:
                r = run_one(agent, comp, fam, f"board:{a.seed + i}", a.seed + i, oid, os.path.join(run_dir, f"obj{i:02d}"),
                            clock, max_decisions=a.decisions, k=a.k, budget_s=a.objective_s,
                            learn_budget_s=a.learn_budget_s)
            except Exception as e:  # noqa: BLE001
                import traceback
                r = {"objective_id": oid, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-3000:]}
            r["wall_s_total"] = time.time() - t0
            r["t_start"], r["decision_start"] = t0, d0
            r["reg"] = reg_measures(comp.web.board)
            r["procedure"] = procedure_measures(agent, oid)
            r["procedure_counts"] = dict(getattr(agent, "proc_counts", {}) or {})
            r["subgoals"] = subgoal_measures(agent, oid, comp.web.board)
            res["objectives"].append(r)
            with open(out_path, "w") as f:
                json.dump(res, f, default=str, indent=1)
            m = r["reg"]
            print(json.dumps({"objective": oid, "progress": round(m["progress"], 3), "account": m["account"],
                              "published": m["published"], "observed": m["observed"],
                              "decisions": len(r["procedure"]["decisions"]), "wall_s": round(r["wall_s_total"], 1),
                              "carried": sum(1 for d in r["procedure"]["decisions"] if d["mode"] == "carried"),
                              "error": r.get("error")}), flush=True)
    finally:
        with contextlib.suppress(Exception):
            agent.close()
    res["wall_s"] = time.time() - res["started"]
    with open(out_path, "w") as f:
        json.dump(res, f, default=str, indent=1)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--name", required=True)
    r.add_argument("--root", required=True)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--objectives", type=int, default=3)
    r.add_argument("--decisions", type=int, default=24)
    r.add_argument("--k", type=int, default=16)
    r.add_argument("--base", default="C")
    r.add_argument("--set", action="append", default=[])
    r.add_argument("--init-from", default="")
    r.add_argument("--init-mode", default="weights")
    r.add_argument("--cpu", action="store_true")
    r.add_argument("--threads", type=int, default=4)
    r.add_argument("--objective-s", type=float, default=5400.0)
    r.add_argument("--learn-budget-s", type=float, default=30.0)
    r.add_argument("--live-context", action="store_true", help="family REGL: the live objective and context")
    r.add_argument("--live-run", default="", help="REGL: a live run directory to read CAM's notes and reasoning from")
    r.add_argument("--no-notes", action="store_true", help="REGL: without the carried-notes index (a measurement)")
    r.add_argument("--ports", default="", help="REGL: DISCORD,WEB ports of the staging services (parallel runs)")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return cmd_run(a)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

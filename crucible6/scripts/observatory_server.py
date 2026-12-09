#!/usr/bin/env python
"""Read-only, token-authenticated HTTP server for the Observatory reports, replays and world inspector (stdlib only).

    PYTHONPATH=src python scripts/observatory_server.py --root reports --port 17311 --token-file <state>/token

* Binds to loopback only (127.0.0.1 / ::1). There is no free external port on the research instance, so remote access
  is an SSH local forward (docs/OBSERVATORY.md section 4); nothing is exposed publicly.
* Token authentication on every path except /healthz: `Authorization: Bearer <token>`, `?token=<token>` (answered
  with an HttpOnly, SameSite=Strict cookie and a redirect to the same path without the token), or that cookie. The
  token is compared in constant time. It is read from --token-file (created 0600 with a random value by
  --create-token when absent); `--no-auth` exists for tests only and is refused for a non-loopback bind anyway.
* GET and HEAD only; every other method is 405. Nothing is written, uploaded or executed; no query parameter
  reaches the filesystem. Paths are resolved and confined to the served roots (no traversal, no symlink escape).
* /                      -> redirect to /reports/latest/index.html
* /reports/<path>        -> files under --root (directory requests list their entries)
* /reports/assets/plotly.min.js -> the file if present, else plotly.js from the installed package (offline)
* /snapshot/<path>       -> files under --snapshot-root (the single-file HTML snapshot), when given
* /status                -> the service state JSON (observatory_service.py), when given
* /healthz               -> "ok" (no authentication, no data)
"""
from __future__ import annotations

import argparse
import hmac
import html
import json
import mimetypes
import os
import posixpath
import secrets
import sys
import urllib.parse
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

C6 = Path(__file__).resolve().parents[1]
LOOPBACK = ("127.0.0.1", "::1", "localhost")
COOKIE = "c6obs_session"
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "SAMEORIGIN",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
    "Content-Security-Policy": "default-src 'self' 'unsafe-inline' data: blob:; object-src 'none'; base-uri 'none'; "
                               "form-action 'none'",
}
mimetypes.add_type("text/markdown; charset=utf-8", ".md")
mimetypes.add_type("application/x-ndjson", ".jsonl")
mimetypes.add_type("text/csv; charset=utf-8", ".csv")
mimetypes.add_type("image/svg+xml", ".svg")


@lru_cache(maxsize=1)
def packaged_plotly() -> bytes | None:
    try:
        from plotly.offline import get_plotlyjs
    except ImportError:
        return None
    return get_plotlyjs().encode()


def confine(root: Path, rel: str) -> Path | None:
    """The resolved path of `rel` under `root`, or None if it escapes root (.., absolute parts, symlinks out)."""
    rel = posixpath.normpath("/" + rel).lstrip("/")
    if rel in ("", "."):
        cand = root
    else:
        cand = root / rel
    try:
        real = cand.resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    rroot = root.resolve()
    if real != rroot and rroot not in real.parents:
        return None
    return real


def read_token(path) -> str:
    """The token in `path` (stripped). Refuses an empty token or a file readable by group / others."""
    p = Path(path)
    st = p.stat()
    if st.st_mode & 0o077:
        raise PermissionError(f"token file {p} must not be readable by group or others (chmod 600)")
    tok = p.read_text().strip()
    if len(tok) < 32:
        raise ValueError(f"token in {p} is too short (>= 32 characters)")
    return tok


def create_token(path) -> str:
    """Create `path` with a fresh random token (0600, parent 0700) unless it exists; return the token."""
    p = Path(path)
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(p.parent, 0o700)
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.write(fd, (secrets.token_urlsafe(32) + "\n").encode())
        finally:
            os.close(fd)
    return read_token(p)


def _cookie_value(header: str | None) -> str | None:
    for part in (header or "").split(";"):
        k, _, v = part.strip().partition("=")
        if k == COOKIE:
            return v
    return None


def make_handler(root: Path, token: str | None = None, extra_roots: dict | None = None, status_fn=None):
    """`token` None disables authentication (tests only). `extra_roots`: {url prefix: directory}, e.g.
    {"snapshot": Path(...)}. `status_fn`: () -> dict served at /status."""
    extra = {k.strip("/"): Path(v) for k, v in (extra_roots or {}).items()}

    class Handler(BaseHTTPRequestHandler):
        server_version = "CrucibleObservatory/2"
        sys_version = ""

        def log_message(self, fmt, *args):
            sys.stdout.write("%s %s\n" % (self.log_date_time_string(), fmt % args))
            sys.stdout.flush()

        def _send(self, code: int, body: bytes, ctype: str = "text/plain; charset=utf-8", head_only=False,
                  extra: dict | None = None):
            self.send_response(code)
            for k, v in {**SECURITY_HEADERS, **(extra or {})}.items():
                self.send_header(k, v)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if not head_only:
                self.wfile.write(body)

        def _deny(self):
            self._send(405, b"read-only server: GET and HEAD only\n", extra={"Allow": "GET, HEAD"})

        do_POST = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = do_TRACE = do_CONNECT = _deny

        def do_HEAD(self):
            self._get(head_only=True)

        def do_GET(self):
            self._get(head_only=False)

        # ---------------------------------------------------------------- authentication
        def _authorised(self, query: dict) -> tuple[bool, bool]:
            """(authorised, via_query)."""
            if token is None:
                return True, False
            auth = self.headers.get("Authorization") or ""
            if auth.startswith("Bearer ") and hmac.compare_digest(auth[7:].strip().encode(), token.encode()):
                return True, False
            ck = _cookie_value(self.headers.get("Cookie"))
            if ck is not None and hmac.compare_digest(ck.encode(), token.encode()):
                return True, False
            q = (query.get("token") or [None])[0]
            if q is not None and hmac.compare_digest(q.encode(), token.encode()):
                return True, True
            return False, False

        def _get(self, head_only: bool):
            parts = urllib.parse.urlsplit(self.path)
            path = urllib.parse.unquote(parts.path)
            if "\x00" in path:
                return self._send(400, b"bad path\n", head_only=head_only)
            if path == "/healthz":
                return self._send(200, b"ok\n", head_only=head_only)
            query = urllib.parse.parse_qs(parts.query)
            ok, via_query = self._authorised(query)
            if not ok:
                return self._send(401, b"Crucible Observatory: token required (Authorization: Bearer <token>, or "
                                       b"open /?token=<token> once in the browser)\n", head_only=head_only,
                                  extra={"WWW-Authenticate": 'Bearer realm="crucible-observatory"'})
            if via_query:                                 # set the session cookie and drop the token from the URL
                rest = urllib.parse.urlencode([(k, v) for k, vs in query.items() if k != "token" for v in vs],
                                              doseq=True)
                loc = (parts.path or "/") + (f"?{rest}" if rest else "")
                return self._send(302, b"", head_only=head_only, extra={
                    "Location": loc, "Set-Cookie": f"{COOKIE}={token}; HttpOnly; SameSite=Strict; Path=/"})
            if path in ("", "/"):
                return self._send(302, b"", head_only=head_only, extra={"Location": "/reports/latest/index.html"})
            if path == "/status":
                body = json.dumps(status_fn() if status_fn else {"status": "no service state"}, indent=1,
                                  sort_keys=True, default=str).encode()
                return self._send(200, body, "application/json", head_only)
            prefix, _, rel = path.lstrip("/").partition("/")
            if prefix == "reports":
                base = root
            elif prefix in extra:
                base = extra[prefix]
            else:
                return self._send(404, b"not found\n", head_only=head_only)
            target = confine(base, rel)
            if target is None:
                if prefix == "reports" and rel == "assets/plotly.min.js" and packaged_plotly() is not None:
                    return self._send(200, packaged_plotly(), "application/javascript", head_only)
                return self._send(404, b"not found\n", head_only=head_only)
            if target.is_dir():
                idx = target / "index.html"
                if idx.is_file() and not path.endswith("/"):
                    return self._send(302, b"", head_only=head_only, extra={"Location": path + "/index.html"})
                return self._listing(target, path, head_only)
            ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            if ctype.startswith("text/") and "charset" not in ctype:
                ctype += "; charset=utf-8"
            try:
                data = target.read_bytes()
            except OSError:
                return self._send(404, b"not found\n", head_only=head_only)
            return self._send(200, data, ctype, head_only)

        def _listing(self, d: Path, path: str, head_only: bool):
            base = path.rstrip("/")
            items = []
            for p in sorted(d.iterdir()):
                if p.name.startswith("."):
                    continue
                n = p.name + ("/" if p.is_dir() else "")
                items.append(f'<li><a href="{html.escape(base + "/" + n)}">{html.escape(n)}</a></li>')
            body = (f"<!doctype html><meta charset='utf-8'><title>{html.escape(path)}</title>"
                    f"<h1>{html.escape(path)}</h1><ul>{''.join(items)}</ul>").encode()
            self._send(200, body, "text/html; charset=utf-8", head_only)

    return Handler


def add_server_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--root", default=str(C6 / "reports"), help="reports root (contains latest/)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=17311)
    ap.add_argument("--token-file", default=None, help="file holding the access token (0600)")
    ap.add_argument("--create-token", action="store_true", help="create --token-file with a random token if absent")
    ap.add_argument("--snapshot-root", default=None, help="directory served at /snapshot/ (single-file snapshot)")
    ap.add_argument("--no-auth", action="store_true", help="TESTS ONLY: serve without a token")


def resolve_token(a) -> str | None:
    if a.no_auth:
        return None
    if not a.token_file:
        raise SystemExit("--token-file is required (or --no-auth, tests only)")
    return create_token(a.token_file) if a.create_token else read_token(a.token_file)


def build_server(a, status_fn=None) -> ThreadingHTTPServer:
    if a.host not in LOOPBACK:
        raise SystemExit(f"refusing to bind {a.host}: loopback only (reach it through an SSH local forward)")
    root = Path(a.root).resolve()
    if not root.is_dir():
        raise SystemExit(f"reports root {root} does not exist")
    extra = {"snapshot": Path(a.snapshot_root).resolve()} if a.snapshot_root else {}
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(root, resolve_token(a), extra, status_fn))
    srv.daemon_threads = True
    return srv


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_server_args(ap)
    a = ap.parse_args(argv)
    try:
        srv = build_server(a)
    except SystemExit as e:
        print(e, file=sys.stderr)
        return 2
    print(f"observatory serving {Path(a.root).resolve()} on http://{a.host}:{a.port}/ (read-only, "
          f"{'NO AUTH (test mode)' if a.no_auth else 'token auth'})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    sys.exit(main())

#!/usr/bin/env python
"""Read-only HTTP server for the Observatory reports, replays and world inspector (stdlib only).

    PYTHONPATH=src python scripts/observatory_server.py --root reports --port 17311

* Binds to loopback only (127.0.0.1 / ::1); external access goes through the instance's authenticated edge (Caddy
  token auth, wired by the lead), never through this process.
* GET and HEAD only; every other method is 405. Nothing is written, uploaded or executed; no query parameter
  reaches the filesystem. Paths are resolved and confined to the served roots (no traversal, no symlink escape).
* /                      -> redirect to /reports/latest/index.html
* /reports/<path>        -> files under --root (directory requests list their entries)
* /reports/assets/plotly.min.js -> the file if present, else plotly.js from the installed package (offline)
* /healthz               -> "ok"
"""
from __future__ import annotations

import argparse
import html
import mimetypes
import os
import posixpath
import sys
import urllib.parse
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

C6 = Path(__file__).resolve().parents[1]
LOOPBACK = ("127.0.0.1", "::1", "localhost")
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


def make_handler(root: Path):
    class Handler(BaseHTTPRequestHandler):
        server_version = "CrucibleObservatory/1"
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

        def _get(self, head_only: bool):
            path = urllib.parse.unquote(urllib.parse.urlsplit(self.path).path)
            if "\x00" in path:
                return self._send(400, b"bad path\n", head_only=head_only)
            if path in ("", "/"):
                return self._send(302, b"", head_only=head_only, extra={"Location": "/reports/latest/index.html"})
            if path == "/healthz":
                return self._send(200, b"ok\n", head_only=head_only)
            if not path.startswith("/reports/") and path != "/reports":
                return self._send(404, b"not found\n", head_only=head_only)
            rel = path[len("/reports"):].lstrip("/")
            target = confine(root, rel)
            if target is None:
                if rel == "assets/plotly.min.js" and packaged_plotly() is not None:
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(C6 / "reports"), help="reports root (contains latest/)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=17311)
    a = ap.parse_args(argv)
    if a.host not in LOOPBACK:
        print(f"refusing to bind {a.host}: loopback only (expose through the authenticated edge)", file=sys.stderr)
        return 2
    root = Path(a.root).resolve()
    if not root.is_dir():
        print(f"reports root {root} does not exist", file=sys.stderr)
        return 2
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(root))
    srv.daemon_threads = True
    print(f"observatory serving {root} on http://{a.host}:{a.port}/ (read-only)", flush=True)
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

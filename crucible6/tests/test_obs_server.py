"""Observatory HTTP server: loopback-only, read-only (GET/HEAD), confined to the reports root."""
from __future__ import annotations

import http.client
import importlib.util
import json
import os
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("observatory_server",
                                              Path(__file__).resolve().parents[1] / "scripts" / "observatory_server.py")
srv_mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(srv_mod)


@pytest.fixture()
def server(tmp_path):
    root = tmp_path / "reports"
    (root / "latest").mkdir(parents=True)
    (root / "latest" / "index.html").write_text("<p>ok</p>")
    (tmp_path / "secret.txt").write_text("outside")
    os.symlink(tmp_path / "secret.txt", root / "latest" / "escape.txt")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.make_handler(root))
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    yield httpd.server_address[1], root
    httpd.shutdown()
    httpd.server_close()


def _req(port, method, path):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request(method, path)
    r = c.getresponse()
    body = r.read()
    c.close()
    return r.status, dict(r.getheaders()), body


def test_serves_reports_read_only(server):
    port, root = server
    st, h, _ = _req(port, "GET", "/")
    assert st == 302 and h["Location"] == "/reports/latest/index.html"
    st, h, body = _req(port, "GET", "/reports/latest/index.html")
    assert st == 200 and body == b"<p>ok</p>" and h["X-Content-Type-Options"] == "nosniff"
    for m in ("POST", "PUT", "DELETE", "PATCH"):
        assert _req(port, m, "/reports/latest/index.html")[0] == 405
    assert (root / "latest" / "index.html").read_text() == "<p>ok</p>"


def test_confinement(server):
    port, _ = server
    for p in ("/reports/../../secret.txt", "/reports/latest/escape.txt", "/reports/%2e%2e/%2e%2e/secret.txt",
              "/etc/passwd", "/reports/latest/missing.html"):
        assert _req(port, "GET", p)[0] == 404, p


def test_plotly_asset_offline(server):
    port, _ = server
    st, h, body = _req(port, "GET", "/reports/assets/plotly.min.js")
    assert st == 200 and len(body) > 1_000_000 and h["Content-Type"] == "application/javascript"


def test_refuses_non_loopback(tmp_path):
    assert srv_mod.main(["--root", str(tmp_path), "--host", "0.0.0.0", "--port", "0"]) == 2


# ------------------------------------------------------------------------------------------------ token auth (R1)
TOKEN = "t" * 40


@pytest.fixture()
def auth_server(tmp_path):
    root = tmp_path / "reports"
    (root / "latest").mkdir(parents=True)
    (root / "latest" / "index.html").write_text("<p>ok</p>")
    snap = tmp_path / "snapshot"
    snap.mkdir()
    (snap / "latest.html").write_text("<p>snap</p>")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.make_handler(
        root, TOKEN, {"snapshot": snap}, status_fn=lambda: {"watcher": "ok"}))
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    yield httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()


def _req2(port, method, path, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request(method, path, headers=headers or {})
    r = c.getresponse()
    body = r.read()
    c.close()
    return r.status, dict(r.getheaders()), body


def test_token_required_everywhere_but_healthz(auth_server):
    port = auth_server
    for p in ("/", "/reports/latest/index.html", "/snapshot/latest.html", "/status", "/reports/assets/plotly.min.js"):
        st, h, body = _req2(port, "GET", p)
        assert st == 401 and body.startswith(b"Crucible Observatory: token required"), p
        assert h["WWW-Authenticate"].startswith("Bearer")
    assert _req2(port, "GET", "/healthz")[:3:2] == (200, b"ok\n")
    bad = {"Authorization": "Bearer " + "x" * 40}
    assert _req2(port, "GET", "/reports/latest/index.html", bad)[0] == 401
    assert _req2(port, "GET", "/reports/latest/index.html?token=wrong")[0] == 401
    assert _req2(port, "GET", "/reports/latest/index.html", {"Cookie": "c6obs_session=wrong"})[0] == 401


def test_bearer_cookie_and_query_token(auth_server):
    port = auth_server
    ok = {"Authorization": f"Bearer {TOKEN}"}
    st, _, body = _req2(port, "GET", "/reports/latest/index.html", ok)
    assert st == 200 and body == b"<p>ok</p>"
    st, _, body = _req2(port, "GET", "/snapshot/latest.html", ok)
    assert st == 200 and body == b"<p>snap</p>"
    st, _, body = _req2(port, "GET", "/status", ok)
    assert st == 200 and json.loads(body) == {"watcher": "ok"}
    st, h, _ = _req2(port, "GET", f"/reports/latest/index.html?token={TOKEN}&x=1")
    assert st == 302 and h["Location"] == "/reports/latest/index.html?x=1" and TOKEN not in h["Location"]
    assert "HttpOnly" in h["Set-Cookie"] and "SameSite=Strict" in h["Set-Cookie"]
    cookie = h["Set-Cookie"].split(";")[0]
    st, _, body = _req2(port, "GET", "/reports/latest/index.html", {"Cookie": f"other=1; {cookie}"})
    assert st == 200 and body == b"<p>ok</p>"
    assert _req2(port, "POST", "/reports/latest/index.html", ok)[0] == 405


def test_token_file_rules(tmp_path):
    p = tmp_path / "state" / "token"
    tok = srv_mod.create_token(p)
    assert len(tok) >= 32 and (p.stat().st_mode & 0o777) == 0o600
    assert srv_mod.create_token(p) == tok                                  # never overwritten
    os.chmod(p, 0o644)
    with pytest.raises(PermissionError):
        srv_mod.read_token(p)
    assert srv_mod.main(["--root", str(tmp_path), "--port", "0"]) == 2     # no token file and no --no-auth: refused

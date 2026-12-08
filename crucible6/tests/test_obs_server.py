"""Observatory HTTP server: loopback-only, read-only (GET/HEAD), confined to the reports root."""
from __future__ import annotations

import http.client
import importlib.util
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

"""Guarded HTTP for the web executor: public addresses only, every hop authorized, bounded.

A URL is fetched only when

* its scheme is http or https and it carries no credentials;
* its host is not an address or name of this machine or its networks (loopback, private, link-local, metadata,
  this machine's own addresses, ``localhost`` / single-label / ``.internal``-style names) -- checked on the name and
  again on every address the name resolves to;
* the authorization layer allows it (``check(url, hop, addresses)`` is called for the first request and for every
  redirect hop before anything is sent).

The name is resolved once per hop and the connection goes only to those checked addresses (a pinned httpcore
network backend), so a DNS answer that changes between check and connect cannot reach this machine (DNS rebinding).
There is no exception for any local service: the operator's own search service is reached by ``web.search`` through
its configured endpoint, never through ``web.fetch``.
"""
from __future__ import annotations

import ipaddress
import socket
import ssl
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlsplit

import httpcore
import httpx

from ..auth import localnet

_REDIRECTS = (301, 302, 303, 307, 308)


class Blocked(Exception):
    """The request was not sent: the destination is not a public address, the URL is unusable, or the authorization
    layer refused it (``decision`` is then set)."""

    def __init__(self, reason: str, *, kind: str = "address", url: str = "", decision: Any = None):
        super().__init__(reason)
        self.reason, self.kind, self.url, self.decision = reason, kind, url, decision


class FetchFailed(Exception):
    """The request was sent (or attempted) and failed: DNS, connection, TLS, timeout, too many redirects."""

    def __init__(self, reason: str, *, kind: str = "network", url: str = "", timed_out: bool = False,
                 exception: Optional[BaseException] = None):
        super().__init__(reason)
        self.reason, self.kind, self.url, self.timed_out, self.exception = reason, kind, url, timed_out, exception


def address_reason(ip: str) -> str:
    """'' for a public (global) address, else why it is refused."""
    try:
        a = ipaddress.ip_address(ip.strip("[]").split("%", 1)[0])
    except ValueError:
        return "not an IP address"
    try:
        cls = localnet.ip_class(a)
    except Exception:  # noqa: BLE001 — classification helpers read /proc; never let them open the gate
        cls = ""
    if cls:
        return cls
    c = ipaddress.ip_address(localnet.canonical_ip(a))
    if not c.is_global:
        return "not a public address"
    return ""


def host_reason(host: str) -> str:
    """'' when a host *name or literal* may be fetched (before resolution), else why not."""
    h = (host or "").strip().lower().rstrip(".")
    if not h:
        return "no host"
    try:
        ipaddress.ip_address(h.strip("[]"))
        return address_reason(h)
    except ValueError:
        pass
    try:
        kind = localnet.local_kind(h)
    except Exception:  # noqa: BLE001
        kind = "unclassified"
    return kind


#: exact (host, port) of the operator's owned sites (task ``resources.owned_sites[].base_url``, e.g. CAM's website on
#: this instance's public address): CAM may read its own published pages there. Nothing else of this machine.
OWNED_ENDPOINTS: set = set()


def register_owned(base_url: str) -> None:
    try:
        u = urlsplit(str(base_url))
        if u.scheme in ("http", "https") and u.hostname:
            OWNED_ENDPOINTS.add((u.hostname.lower(), u.port or (443 if u.scheme == "https" else 80)))
    except ValueError:
        pass


def check_url(url: str) -> Tuple[str, str, int]:
    """(scheme, host, port) of a fetchable URL, or :class:`Blocked`."""
    try:
        u = urlsplit(url)
        port = u.port
    except ValueError as e:
        raise Blocked(f"unusable URL: {e}", kind="url", url=url)
    if u.scheme not in ("http", "https"):
        raise Blocked(f"scheme {u.scheme!r} is not fetched (http and https only)", kind="url", url=url)
    if u.username or u.password:
        raise Blocked("credentials must not be embedded in the URL", kind="url", url=url)
    host = (u.hostname or "").lower()
    if (host, port or (443 if u.scheme == "https" else 80)) in OWNED_ENDPOINTS:
        return u.scheme, host, port or (443 if u.scheme == "https" else 80)
    why = host_reason(host)
    if why:
        raise Blocked(f"{host or 'the URL'} is an address or name of this machine or its networks ({why}); "
                      f"web tools reach public addresses only", kind="address", url=url)
    return u.scheme, host, port or (443 if u.scheme == "https" else 80)


def resolve(host: str, port: int, timeout_s: float = 10.0) -> List[str]:
    """Public addresses of ``host`` (IPv4 first). :class:`Blocked` when any answer is not public; :class:`FetchFailed`
    when the name does not resolve."""
    h = host.strip("[]")
    try:
        ipaddress.ip_address(h)
        addrs = [h]
    except ValueError:
        box: Dict[str, Any] = {}

        def run() -> None:
            try:
                box["infos"] = socket.getaddrinfo(h, port, type=socket.SOCK_STREAM)
            except Exception as e:  # noqa: BLE001
                box["error"] = e
        t = threading.Thread(target=run, daemon=True)
        t.start()
        t.join(timeout_s)
        if t.is_alive():
            raise FetchFailed(f"DNS lookup of {h} timed out after {timeout_s:g} s", kind="dns", timed_out=True)
        if "error" in box:
            raise FetchFailed(f"the name {h} does not resolve ({type(box['error']).__name__}: {box['error']})",
                              kind="dns", exception=box["error"])
        infos = box.get("infos") or []
        addrs = list(dict.fromkeys(i[4][0] for i in sorted(infos, key=lambda i: i[0] != socket.AF_INET)))
    if not addrs:
        raise FetchFailed(f"the name {h} has no address", kind="dns")
    if (h.lower(), int(port)) in OWNED_ENDPOINTS:   # the operator's own site at this machine's address
        return addrs
    for ip in addrs:
        why = address_reason(ip)
        if why:
            raise Blocked(f"{h} resolves to {ip} ({why}), an address of this machine or a private network; web "
                          f"tools reach public addresses only", kind="address")
    return addrs


class _PinnedBackend(httpcore.NetworkBackend):
    """Connects only to the addresses checked for the current hop (``pins[(host, port)]``)."""

    def __init__(self) -> None:
        self.pins: Dict[Tuple[str, int], List[str]] = {}
        self.peer: str = ""
        self._inner = httpcore.SyncBackend()

    def connect_tcp(self, host: str, port: int, timeout: Optional[float] = None, local_address: Optional[str] = None,
                    socket_options: Any = None) -> httpcore.NetworkStream:
        addrs = self.pins.get((host.lower().strip("[]"), int(port)))
        if not addrs:
            raise Blocked(f"connection to {host}:{port} was not checked", kind="address")
        last: Optional[BaseException] = None
        # the operator's own site at this machine's address (register_owned: exact host and port) was checked by
        # resolve with that exemption; elsewhere pins hold public addresses only (live run 8: web.fetch of CAM's own
        # site skipped every address here and reported "no checked address ... accepted the connection: None")
        owned = (host.lower().strip("[]"), int(port)) in OWNED_ENDPOINTS
        for ip in addrs:
            if address_reason(ip) and not owned:        # belt and braces
                continue
            try:
                stream = self._inner.connect_tcp(ip, port, timeout=timeout, local_address=local_address,
                                                 socket_options=socket_options)
                self.peer = ip
                return stream
            except httpcore.ConnectError as e:
                last = e
            except httpcore.ConnectTimeout as e:
                last = e
        if isinstance(last, httpcore.ConnectTimeout):
            raise last
        raise httpcore.ConnectError(f"no checked address of {host} accepted the connection: {last!r}")

    def connect_unix_socket(self, *a: Any, **k: Any) -> httpcore.NetworkStream:  # pragma: no cover
        raise Blocked("unix sockets are not reachable", kind="address")

    def sleep(self, seconds: float) -> None:  # pragma: no cover
        time.sleep(seconds)


def _client(backend: _PinnedBackend, timeout_s: float) -> httpx.Client:
    t = httpx.HTTPTransport(retries=0)
    ssl_ctx = getattr(getattr(t, "_pool", None), "_ssl_context", None) or ssl.create_default_context()
    t._pool = httpcore.ConnectionPool(ssl_context=ssl_ctx, network_backend=backend, max_connections=4,  # noqa: SLF001
                                      retries=0, http1=True, http2=False)
    return httpx.Client(transport=t, follow_redirects=False, trust_env=False, timeout=timeout_s)


@dataclass
class Fetched:
    url: str                                    # what was asked for
    final_url: str                              # after redirects
    status: int
    headers: Dict[str, str]
    body: bytes
    truncated: bool                             # stopped reading at max_bytes
    redirects: List[str] = field(default_factory=list)
    peer_ip: str = ""
    elapsed_s: float = 0.0

    @property
    def content_type(self) -> str:
        return self.headers.get("content-type", "").split(";")[0].strip().lower()

    @property
    def charset(self) -> str:
        ct = self.headers.get("content-type", "")
        for part in ct.split(";")[1:]:
            k, _, v = part.strip().partition("=")
            if k.lower() == "charset" and v:
                return v.strip().strip('"')
        return ""


def fetch(url: str, *, check: Callable[[str, int, List[str]], None], timeout_s: float = 20.0,
          max_bytes: int = 5_000_000, max_redirects: int = 5, headers: Optional[Dict[str, str]] = None,
          cancel: Any = None, deadline: float = 0.0, clock: Callable[[], float] = time.time) -> Fetched:
    """GET ``url`` following up to ``max_redirects`` redirects, each hop checked (see module docstring).

    ``check(url, hop, addresses)`` must raise :class:`Blocked` when the authorization layer refuses the hop."""
    backend = _PinnedBackend()
    t0 = time.perf_counter()
    hops: List[str] = []
    cur = url
    with _client(backend, timeout_s) as client:
        for hop in range(max_redirects + 1):
            if cancel is not None and cancel.is_set():
                raise FetchFailed("cancelled", kind="cancelled", url=cur)
            left = (deadline - clock()) if deadline else timeout_s
            if left <= 0:
                raise FetchFailed("the action's deadline passed before the request was sent", kind="timeout",
                                  url=cur, timed_out=True)
            _scheme, _host, port = check_url(cur)
            try:
                host = httpx.URL(cur).raw_host.decode("ascii").lower().strip("[]")   # as httpcore will connect
            except Exception as e:  # noqa: BLE001 — e.g. an invalid international name
                raise Blocked(f"unusable URL: {e}", kind="url", url=cur)
            addrs = resolve(host, port, timeout_s=min(10.0, max(1.0, left)))
            check(cur, hop, addrs)
            backend.pins = {(host, port): addrs}
            try:
                with client.stream("GET", cur, headers=dict(headers or {}), timeout=min(timeout_s, max(1.0, left))) as r:
                    status, rh = r.status_code, {k.lower(): v for k, v in r.headers.items()}
                    if status in _REDIRECTS and rh.get("location"):
                        nxt = urljoin(cur, rh["location"])
                        hops.append(cur)
                        cur = nxt
                        continue
                    chunks, size, truncated = [], 0, False
                    for chunk in r.iter_bytes():
                        chunks.append(chunk)
                        size += len(chunk)
                        if size >= max_bytes:
                            truncated = True
                            break
                        if cancel is not None and cancel.is_set():
                            raise FetchFailed("cancelled", kind="cancelled", url=cur)
                    body = b"".join(chunks)[:max_bytes]
            except Blocked:
                raise
            except httpx.TimeoutException as e:
                raise FetchFailed(f"{type(e).__name__} while fetching {cur}", kind="timeout", url=cur, timed_out=True,
                                  exception=e)
            except httpx.HTTPError as e:
                raise FetchFailed(f"{type(e).__name__}: {e}", kind="network", url=cur, exception=e)
            return Fetched(url=url, final_url=cur, status=status, headers=rh, body=body, truncated=truncated,
                           redirects=hops, peer_ip=backend.peer, elapsed_s=time.perf_counter() - t0)
    raise FetchFailed(f"more than {max_redirects} redirects (last: {cur})", kind="redirects", url=cur)

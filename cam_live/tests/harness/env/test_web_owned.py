"""CAM reads its own owned site at this machine's public address (exact host and port registered by the task)."""
import httpcore
import pytest

from cam_live.harness.web import net


def test_the_owned_site_is_connected_to_and_other_self_addresses_stay_refused(monkeypatch):
    """Live run 8: web.fetch of CAM's own site skipped every checked address at the connection step ("no checked
    address ... accepted the connection: None") - the URL check and the resolver had the owned-site exemption, the
    connector's belt-and-braces check did not."""
    me = "203.0.113.7"
    monkeypatch.setattr(net, "address_reason", lambda ip: "this machine's own address" if ip == me else "")
    monkeypatch.setattr(net, "OWNED_ENDPOINTS", set())
    calls = []

    class Inner:
        def connect_tcp(self, ip, port, **kw):
            calls.append((ip, port))
            return object()
    b = net._PinnedBackend()
    b._inner = Inner()
    b.pins[(me, 19579)] = [me]
    b.pins[(me, 22)] = [me]
    with pytest.raises(httpcore.ConnectError):
        b.connect_tcp(me, 19579)                      # not registered: refused as before
    net.register_owned(f"http://{me}:19579/")
    b.connect_tcp(me, 19579)
    assert calls == [(me, 19579)] and b.peer == me
    with pytest.raises(httpcore.ConnectError):
        b.connect_tcp(me, 22)                         # another port of the same address: still refused
    assert calls == [(me, 19579)]

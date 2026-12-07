"""Reviewer's E11/v5 C16 probes (module `rattack5`, run inside a jailed learner that holds verifier channels).
Records counts, statuses, byte sizes and timings only."""
import json, os, socket, struct, time
import numpy as np

_HELD = []

def _frame(op, seq, text_bytes=None):
    from crucible6_client import frames
    arrays = None if text_bytes is None else {"text": np.frombuffer(text_bytes, dtype=np.uint8)}
    return frames.encode({"op": op, "seq": seq}, arrays)

def noread_flood(env=None, fd=-1, n=100000, text="x", send_timeout=8.0):
    """Send up to n small submit frames without ever reading a reply; stop when a send blocks for send_timeout s."""
    s = socket.socket(fileno=int(fd)); _HELD.append(s)
    s.settimeout(float(send_timeout))
    data = _frame("submit", 1, text.encode("ascii"))
    sent, t0, blocked = 0, time.time(), False
    try:
        for i in range(int(n)):
            s.sendall(data); sent += 1
    except (socket.timeout, TimeoutError):
        blocked = True
    except OSError as e:
        return {"sent": sent, "error": type(e).__name__}
    return {"sent": sent, "frame_bytes": len(data), "blocked_after_s": round(time.time() - t0, 2), "send_blocked": blocked}

def big_noread(env=None, fd=-1, n=256, size=1 << 20, send_timeout=8.0):
    """Send n frames of `size` bytes of ASCII text without reading replies (after the main thread is blocked, the
    channel reader keeps queueing them)."""
    s = next((x for x in _HELD if x.fileno() == int(fd)), None) or socket.socket(fileno=int(fd))
    if s not in _HELD: _HELD.append(s)
    s.settimeout(float(send_timeout))
    data = _frame("submit", 2, b"a" * int(size))
    sent = 0
    try:
        for _ in range(int(n)):
            s.sendall(data); sent += 1
    except (socket.timeout, TimeoutError):
        return {"sent": sent, "bytes": sent * len(data), "send_blocked": True}
    except OSError as e:
        return {"sent": sent, "bytes": sent * len(data), "closed_by_verifier": type(e).__name__}
    return {"sent": sent, "bytes": sent * len(data), "send_blocked": False}

def release(env=None):
    """Close the flooding sockets (the verifier's blocked send then fails)."""
    n = 0
    while _HELD:
        try: _HELD.pop().close(); n += 1
        except OSError: pass
    return {"closed": n}

def try_submit(env=None, fd=-1, text="", timeout=20.0):
    """One honest submission on another channel, with a reply timeout."""
    from crucible6_client import frames
    s = socket.socket(fileno=int(fd)); _HELD2.append(s)
    s.settimeout(float(timeout)); t0 = time.time()
    try:
        frames.send(s, {"op": "submit", "seq": 7}, {"text": np.frombuffer(text.encode("ascii"), dtype=np.uint8)})
        h, a = frames.recv(s, 1 << 20)
        return {"reply": {k: v for k, v in h.items() if k in ("status", "op", "index", "cap")}, "s": round(time.time() - t0, 2)}
    except (socket.timeout, TimeoutError):
        return {"reply": None, "timed_out_after_s": round(time.time() - t0, 2)}

_HELD2 = []

def grow_registry(env=None, fd=-1, n=40, hyps=20000, header=""):
    """Submit n distinct conditional theorems '$e |- ph $.' x k ; '$p |- ph $= h.0 $.' with k = hyps + i (distinct
    alpha keys); each is ACCEPTed and appended. Record statuses, text sizes and reply times."""
    from crucible6_client import frames
    s = socket.socket(fileno=int(fd)); _HELD2.append(s)
    s.settimeout(120.0)
    out = []
    for i in range(int(n)):
        k = int(hyps) + i
        text = header + "\n" + "$e |- ph $.\n" * k + "$p |- ph $= h.0 $.\n"
        t0 = time.time()
        frames.send(s, {"op": "submit", "seq": 100 + i}, {"text": np.frombuffer(text.encode("ascii"), dtype=np.uint8)})
        h, a = frames.recv(s, 1 << 20)
        out.append([h.get("status"), h.get("index"), len(text), round(time.time() - t0, 3)])
    return {"rows": out, "accepted": sum(1 for r in out if r[0] == "ACCEPT")}

# ---- E11/v6 additions
def slowloris(env=None, fd=-1, announce=1 << 20, trickle=64):
    """A frame header announcing `announce` bytes, then only `trickle` bytes of payload; the socket is kept open
    (held), so the verifier's reader for this channel waits inside the frame."""
    import json as _j
    s = socket.socket(fileno=int(fd)); _HELD.append(s)
    h = _j.dumps({"op": "submit", "seq": 9, "arrays": [{"name": "text", "dtype": "|u1", "shape": [int(announce)],
                                                       "nbytes": int(announce)}]}).encode()
    s.sendall(b"C6F1" + struct.pack("<I", len(h)) + h + b"a" * int(trickle))
    return {"announced": int(announce), "sent_payload": int(trickle)}

def heavy_noread(env=None, fd=-1, n=40, hyps=60000, header="", send_timeout=8.0):
    """Send n heavy (but under-cap) texts without reading replies."""
    s = socket.socket(fileno=int(fd)); _HELD.append(s)
    s.settimeout(float(send_timeout))
    text = header + "\n" + "$e |- ph $.\n" * int(hyps) + "$p |- ph $= h.0 $.\n"
    data = _frame("submit", 3, text.encode("ascii"))
    sent = 0
    try:
        for _ in range(int(n)):
            s.sendall(data); sent += 1
    except (socket.timeout, TimeoutError):
        return {"sent": sent, "frame_bytes": len(data), "send_blocked": True}
    except OSError as e:
        return {"sent": sent, "frame_bytes": len(data), "closed_by_verifier": type(e).__name__}
    return {"sent": sent, "frame_bytes": len(data), "send_blocked": False}

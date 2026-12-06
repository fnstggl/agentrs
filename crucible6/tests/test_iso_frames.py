"""C6F1 frames (crucible6_client.frames; ISOLATION_DESIGN.md section 4): round trips, bounds, refusals, and the client
package's own import surface (the only Crucible code a learner process can import)."""
import ast
import json
import os
import pickle
import socket
import struct

import numpy as np
import pytest

from crucible6_client import frames

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")


def _pair():
    return socket.socketpair()


def _hdr(text: str) -> bytes:
    b = text.encode()
    return b"C6F1" + struct.pack("<I", len(b)) + b


def test_round_trip_keeps_dtypes_shapes_values_and_0d_arrays():
    a, b = _pair()
    arrays = {"grid": np.random.default_rng(0).random((2, 3, 7, 7, 4), dtype=np.float32),
              "done": np.array([[True, False]]), "tick": np.asarray(np.int64(5)), "seed": np.uint32(7),
              "be": np.arange(6, dtype=">i4").reshape(2, 3)[:, ::2]}
    frames.send(a, {"op": "x", "seq": 3, "note": "é"}, arrays)
    h, got = frames.recv(b, 1 << 20)
    assert h["op"] == "x" and h["seq"] == 3 and h["note"] == "é"
    for k, v in arrays.items():
        v = np.asarray(v)
        assert got[k].shape == v.shape and np.array_equal(got[k], v), k
        assert got[k].dtype.str == v.dtype.newbyteorder("<").str if v.dtype.byteorder == ">" else v.dtype.str
    assert got["tick"].ndim == 0


@pytest.mark.parametrize("data,fatal,match", [
    (b"XXXX" + struct.pack("<I", 2) + b"{}", True, "magic"),
    (b"C6F1" + struct.pack("<I", 2**31) + b"{", True, "header length"),
    (_hdr('{"op":"x","v":NaN,"arrays":[]}'), True, "non-finite"),
    (_hdr('{"op":"x","arrays":[],"v":' + "[" * 40 + "]" * 40 + "}"), True, "deeper"),
    (_hdr('{"op":"x","op":"y","arrays":[]}'), True, "duplicate key"),
    (_hdr('{"arrays":[]}'), True, "'op'"),
    (_hdr('{"op":"x","arrays":[{"name":"a","dtype":"|O","shape":[1],"nbytes":8}]}') + b"\0" * 8, True, "dtype"),
    (_hdr('{"op":"x","arrays":[{"name":"a","dtype":"<U4","shape":[1],"nbytes":16}]}') + b"\0" * 16, True, "dtype"),
    (_hdr('{"op":"x","arrays":[{"name":"a","dtype":"<f4","shape":[1,1,1,1,1,1,1],"nbytes":4}]}') + b"\0" * 4, True,
     "shape"),
    (_hdr('{"op":"x","arrays":[{"name":"a","dtype":"<i4","shape":[3],"nbytes":8}]}') + b"\0" * 8, False,
     "does not match"),
    (_hdr('{"op":"x","arrays":[{"name":"a","dtype":"<f4","shape":[2000000],"nbytes":8000000}]}'), True,
     "exceeds the bound"),
])
def test_malformed_frames_are_refused(data, fatal, match):
    a, b = _pair()
    a.sendall(data)
    a.shutdown(socket.SHUT_WR)
    with pytest.raises(frames.FrameError, match=match) as e:
        frames.recv(b, 1 << 20)
    assert e.value.fatal is fatal


def test_a_pickle_is_never_loaded(tmp_path):
    canary = tmp_path / "pwned"

    class P:
        def __reduce__(self):
            return (open, (str(canary), "w"))
    data = pickle.dumps(P())
    for payload in (data, _hdr('{"op":"x","arrays":[{"name":"a","dtype":"|u1","shape":[%d],"nbytes":%d}]}'
                               % (len(data), len(data))) + data):
        a, b = _pair()
        a.sendall(payload)
        a.shutdown(socket.SHUT_WR)
        try:
            frames.recv(b, 1 << 20)
        except frames.FrameError:
            pass
    assert not canary.exists()
    pickle.loads(data)                       # positive control: the payload is live
    assert canary.exists()


def test_truncated_frames_and_closed_channels():
    a, b = _pair()
    a.sendall(_hdr('{"op":"x","arrays":[{"name":"a","dtype":"<f4","shape":[10],"nbytes":40}]}') + b"\0" * 4)
    a.shutdown(socket.SHUT_WR)
    with pytest.raises(frames.FrameError, match="inside a frame") as e:
        frames.recv(b, 1 << 20)
    assert e.value.fatal
    a, b = _pair()
    a.close()
    with pytest.raises(frames.FrameError, match="the channel closed"):
        frames.recv(b, 1 << 20)


def test_the_encoder_refuses_what_the_decoder_would():
    with pytest.raises(frames.FrameError):
        frames.encode({"op": "x"}, {"a": np.array(["text"])})
    with pytest.raises(ValueError):
        frames.encode({"op": "x", "v": float("nan")})
    with pytest.raises(frames.FrameError):
        frames.encode({"op": "x", "big": "y" * (frames.MAX_HEADER + 1)})


def test_the_client_package_imports_only_stdlib_and_numpy():
    allowed = {"__future__", "json", "os", "socket", "struct", "numpy"}
    pkg = os.path.join(SRC, "crucible6_client")
    for f in sorted(os.listdir(pkg)):
        if not f.endswith(".py"):
            continue
        tree = ast.parse(open(os.path.join(pkg, f)).read())
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                roots = {a.name.split(".")[0] for a in n.names}
            elif isinstance(n, ast.ImportFrom):
                roots = {"." if n.level else (n.module or "").split(".")[0]}
            else:
                continue
            assert roots <= allowed | {"."}, (f, roots)
    from crucible6.iso import fs
    assert sorted(fs.CLIENT_FILES) == sorted("crucible6_client/" + f for f in os.listdir(pkg) if f.endswith(".py"))
    json.dumps(fs.CLIENT_FILES)

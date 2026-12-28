"""Everything a learner knows, as immutable bytes: named arrays in stable order, nothing executable, no time stamps, no addresses."""
import hashlib
import json

import numpy as np

MAGIC = b"agentrs-state-1\n"


def pack(d):
    """{name: array} -> bytes. Equal contents give equal bytes."""
    names, blobs = [], []
    for k in sorted(d):
        a = np.ascontiguousarray(d[k])
        if a.dtype.hasobject:
            raise ValueError(f"{k}: only plain numbers can be part of a state")
        a = a.astype(a.dtype.newbyteorder("<"), copy=False)
        names.append([k, a.dtype.str, list(np.shape(d[k]))])
        blobs.append(a.tobytes())
    head = json.dumps(names, separators=(",", ":")).encode()
    return MAGIC + len(head).to_bytes(8, "little") + head + b"".join(blobs)


def unpack(b):
    if type(b) is not bytes or not b.startswith(MAGIC):
        raise ValueError("not a state")
    i = len(MAGIC)
    n = int.from_bytes(b[i:i + 8], "little")
    i, out = i + 8 + n, {}
    for k, t, s in json.loads(b[i - n:i]):
        t = np.dtype(t)
        m = int(np.prod(s, dtype=np.int64)) * t.itemsize
        out[k] = np.frombuffer(b[i:i + m], t).reshape(s).copy()
        i += m
    if i != len(b):
        raise ValueError("bytes left over")
    return out


def digest(b):
    return hashlib.sha256(b).hexdigest()[:16]

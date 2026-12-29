"""A hidden byte source, a sample and a separate block to compress.

All candidate sizes are measured offline to support replay. The evaluator
must mask all but purchased sample labels, and withhold deployment labels
and group names until scoring. All inputs are generated, not corpus files.
The codec actually compresses and reconstructs every block. The goal is
encoded length alone. CPU time, peak memory and probe costs are separate.
"""

import bz2
import zlib

import numpy as np

# The same action order applies to every task. Adjacent actions differ
# only in the compressor. Widths count bytes in one row or record.
_FILTERS = (
    ("raw", 1),
    ("delta", 1),
    ("delta", 4),
    ("delta", 16),
    ("delta", 64),
    ("shuffle", 4),
    ("shuffle", 16),
    ("bits", 1),
)
_COMPRESSORS = (zlib, bz2)
ACTIONS = tuple((kind, width, lib) for kind, width in _FILTERS for lib in _COMPRESSORS)
# Code family, one-hot filter family and nested thresholds for log width.
_FEATURES = np.array(
    [
        [
            1 if lib is bz2 else -1,
            kind == "raw",
            kind == "delta",
            kind == "shuffle",
            kind == "bits",
            width >= 4,
            width >= 16,
            width >= 64,
        ]
        for kind, width, lib in ACTIONS
    ],
    dtype=float,
)
PLAIN_ZLIB = 0
SAMPLE_BYTES = 4096
DEPLOY_BYTES = 8192


def _filter(data, kind, width, reverse=False):
    """Reversible filters for these fixed, aligned block sizes."""
    if kind == "raw":
        return data
    a = np.frombuffer(data, dtype=np.uint8)
    if kind == "delta":
        rows = a.reshape(-1, width)
        if reverse:
            return rows.cumsum(axis=0, dtype=np.uint8).tobytes()
        return np.diff(rows, axis=0, prepend=np.zeros_like(rows[:1])).tobytes()
    if kind == "shuffle":
        shape = (width, -1) if reverse else (-1, width)
        return a.reshape(shape).T.tobytes()
    if kind == "bits":
        shape = (8, -1) if reverse else (-1, 8)
        return np.packbits(np.unpackbits(a).reshape(shape).T).tobytes()
    raise ValueError(kind)


def _measure(data):
    """Count the one-byte pipeline ID and the full compressor stream."""
    scores = np.empty(len(ACTIONS))
    for idx, (kind, width, lib) in enumerate(ACTIONS):
        buf = bytes([idx]) + lib.compress(_filter(data, kind, width), 6)
        mode, stride, codec = ACTIONS[buf[0]]
        decoded = _filter(codec.decompress(buf[1:]), mode, stride, reverse=True)
        if decoded != data:
            raise ValueError(f"lossy pipeline {idx}")
        scores[idx] = 2.0 - 4.0 * len(buf) / len(data)
    return scores


def _chunk(source, draw, n):
    """A source fixes a distribution. Only draw supplies block randomness."""
    s = np.random.default_rng(source)
    r = np.random.default_rng(draw)
    family = s.integers(6)
    if family == 0:  # Interleaved channels with independent temporal drift.
        width = 2 ** int(s.integers(7))
        noise = s.uniform(0.4, 8)
        d = r.normal(0, noise, (n // width, width)).round().astype(np.uint8)
        d[0] = r.integers(256, size=width)
        return d.cumsum(axis=0, dtype=np.uint8).tobytes()
    if family == 1:  # Fixed records with different ranges in each column.
        width = 2 ** int(s.integers(1, 6))
        offsets = s.integers(256, size=width, dtype=np.uint8)
        sizes = 2 ** s.integers(0, 9, size=width)
        fields = r.integers(sizes, size=(n // width, width)).astype(np.uint8)
        return (fields + offsets).tobytes()
    if family == 2:  # Eight binary sensors with different rates of change.
        rates = 10 ** s.uniform(-3, -0.4, 8)
        flips = r.random((n, 8)) < rates
        flags = np.bitwise_xor.accumulate(flips.astype(np.uint8), axis=0)
        return np.packbits(flags, axis=1).tobytes()
    if family == 3:  # Repeated binary records with variable fields.
        width = 2 ** int(s.integers(3, 8))
        templates = s.integers(256, size=(s.integers(2, 24), width), dtype=np.uint8)
        fields = int(s.integers(1, width // 2))
        rows = templates[r.integers(len(templates), size=n // width)]
        rows[:, :fields] = r.integers(256, size=(len(rows), fields))
        return rows.tobytes()
    if family == 4:  # Text with a reusable vocabulary and skewed word counts.
        words = [
            bytes(s.integers(97, 123, size=s.integers(2, 12), dtype=np.uint8))
            for _ in range(s.integers(16, 128))
        ]
        p = np.arange(1, len(words) + 1) ** -s.uniform(0.3, 1.6)
        ids = r.choice(len(words), size=n // 3 + 1, p=p / p.sum())
        return b" ".join(words[i] for i in ids)[:n]
    # Unordered samples from a variable-size palette, up to uniform noise.
    palette = s.permutation(256).astype(np.uint8)[: 2 ** int(s.integers(1, 9))]
    return r.choice(palette, size=n).tobytes()


def codec(seed: int, b: int):
    """Return archive X/Y, sample X/Y, deployment X/Y and analysis groups.

    Each score is 2 - 4 * encoded bytes / raw bytes, so a gain of 0.04
    saves 1% of input size. Expansion is allowed. With probability 1/2 the
    archive shares the source, otherwise it is drawn independently and may
    still share a family. No chunk, label or source metadata enters X.
    """
    rng = np.random.default_rng(seed)
    old_y, y, t = np.empty((3, b, len(ACTIONS)))
    groups = []
    for i in range(b):
        source, other, archive, sample, deploy, coin = rng.integers(2**63, size=6)
        related = bool(coin % 2)
        groups.append("related" if related else "independent")
        old_y[i] = _measure(_chunk(source if related else other, archive, SAMPLE_BYTES))
        y[i] = _measure(_chunk(source, sample, SAMPLE_BYTES))
        t[i] = _measure(_chunk(source, deploy, DEPLOY_BYTES))
    x = np.broadcast_to(_FEATURES, (b, *_FEATURES.shape))
    return x.copy(), old_y, x.copy(), y, x.copy(), t, np.array(groups, dtype=str)


def calibration_order(seed: int = 917591, n: int = 96):
    """Fixed greedy order calibrated on n separate deployment-sized blocks.

    This costs n * 16 extra codec evaluations. Use a distinct seed from
    evaluation. The first action is the best mean fixed choice for zero
    probes. With k probes, choose the highest measured sample score in the
    first k actions. Ties can be resolved in order. Never use group names.
    """
    rng = np.random.default_rng(seed)
    seeds = rng.integers(2**63, size=(n, 2))
    scores = np.array([_measure(_chunk(source, draw, DEPLOY_BYTES)) for source, draw in seeds])
    order = []
    remaining = list(range(len(ACTIONS)))
    while remaining:
        j = max(remaining, key=lambda i: scores[:, order + [i]].max(1).mean())
        order.append(j)
        remaining.remove(j)
    return np.array(order)

"""The hidden-parameter leak audit (contract v4 4.4; E11/v5 C18): a byte scan of everything a learner receives.

Patterns come from the evaluator/world side and never from the learner:
- every value of `schema.HIDDEN_PARAMS` of every configured world:
  - the whole array and each row of a 2-d array;
  - each as the raw int32 bytes and also as float32 and int64 (an observation channel could carry any of them);
  - patterns shorter than MIN_PATTERN bytes, or with fewer than MIN_DISTINCT distinct byte values, are skipped as
    uninformative. A small per-species array such as int32 [0, 1, 2, 3] occurs by chance in compiled libraries;
    every mechanism row and canonical string passes the threshold;
- the exact canonical string of every mechanism program (`rx_cond` row: law.structure, level "exact");
- sealed digests (claims, theorems, sealed targets) supplied by the evaluator.

The streams scanned are:
- every frame the learner receives, recorded by a relay `Tap` between the simulator and the learner;
- what the orchestrator sends it on its control pipe;
- every file it can read (its chroot tree and its slots);
- a snapshot of its process memory: the writable mappings of /proc/<pid>/mem, read under the learner's own
  filesystem uid, which the kernel allows the orchestrator without CAP_SYS_PTRACE.
A positive control plants a pattern in each stream and the same scan must find it.
"""
from __future__ import annotations

import os
import socket
import threading

import numpy as np

MIN_PATTERN = 16
MIN_DISTINCT = 6


def informative(b: bytes) -> bool:
    return len(b) >= MIN_PATTERN and len(set(b)) >= MIN_DISTINCT


def _encodings(name: str, a: np.ndarray):
    a = np.asarray(a)
    if a.dtype.kind not in "iub" or a.size == 0:
        if a.dtype.kind == "f" and a.size:
            yield f"{name}:f{a.dtype.itemsize * 8}", np.ascontiguousarray(a).tobytes()
        return
    yield f"{name}:raw", np.ascontiguousarray(a).tobytes()
    yield f"{name}:f32", np.ascontiguousarray(a.astype("<f4")).tobytes()
    yield f"{name}:i64", np.ascontiguousarray(a.astype("<i8")).tobytes()


def param_patterns(params_list, cfg=None) -> list:
    """[(name, bytes)] of the hidden params of every world in `params_list` (dicts of arrays)."""
    from crucible6 import schema
    out, seen = [], set()

    def add(name, b):
        if informative(b) and b not in seen:
            seen.add(b)
            out.append((name, b))
    for i, p in enumerate(params_list):
        for k in sorted(p):
            if k not in schema.HIDDEN_PARAMS:
                continue
            a = np.asarray(p[k])
            for name, b in _encodings(f"w{i}/{k}", a):
                add(name, b)
            if a.ndim >= 2:
                for r in range(a.shape[0]):
                    for name, b in _encodings(f"w{i}/{k}[{r}]", a[r]):
                        add(name, b)
        if cfg is not None and "rx_cond" in p:
            from crucible6.law import structure
            K = cfg.chemistry.n_species
            rx = {k: p[k] for k in ("rx_reactants", "rx_products", "rx_catalyst") if k in p}
            for r, s in enumerate(structure.fingerprint(p["rx_cond"], K, "exact", rx=rx)):
                if s != "true" and len(s) >= 8:
                    add(f"w{i}/rx_cond[{r}]:canonical", s.encode())
    return out


def digest_patterns(named_hex) -> list:
    """[(name, bytes)] for sealed digests given as hex strings: the hex text and the raw 32 bytes."""
    out = []
    for name, h in named_hex:
        h = str(h)
        out.append((f"{name}:hex", h.encode()))
        try:
            out.append((f"{name}:raw", bytes.fromhex(h)))
        except ValueError:
            pass
    return out


def scan_bytes(data: bytes, patterns) -> list:
    return sorted({name for name, b in patterns if b in data})


def scan_tree(root: str, patterns, skip=(), mirror: bool = True) -> dict:
    """Every regular file below `root` scanned for the patterns. With `mirror` (a learner chroot: its files sit at
    their host paths below `root`), a hit in a file whose bytes equal the host file it mirrors is listed under
    `library_coincidences`: that content was fixed before any world existed, so the match is chance, not a leak.
    Every other hit, including any in the slots or code trees, is listed under `hits`."""
    hits, coincidences, n_files, n_bytes = {}, {}, 0, 0
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if os.path.join(dp, d) not in skip]
        for f in fns:
            p = os.path.join(dp, f)
            try:
                if not os.path.isfile(p) or os.path.islink(p):
                    continue
                with open(p, "rb") as fh:
                    data = fh.read()
            except OSError:
                continue
            n_files += 1
            n_bytes += len(data)
            found = scan_bytes(data, patterns)
            if found:
                rel = os.path.relpath(p, root)
                host = "/" + rel
                same = False
                if mirror and not os.path.realpath(host).startswith(os.path.realpath(root)):
                    try:
                        with open(host, "rb") as fh:
                            same = fh.read() == data
                    except OSError:
                        same = False
                (coincidences if same else hits)[rel] = found
    return {"files": n_files, "bytes": n_bytes, "hits": hits, "library_coincidences": coincidences}


def scan_memory(pid: int, uid: int, patterns) -> dict:
    """Scan the writable mappings of process `pid` (run as filesystem uid `uid`, the process's own)."""
    from .quota import _as_fsuid

    def snap():
        hits, n_regions, n_bytes, errors = {}, 0, 0, 0
        with open(f"/proc/{pid}/maps") as fh:
            maps = fh.read().splitlines()
        with open(f"/proc/{pid}/mem", "rb", buffering=0) as mem:
            for line in maps:
                parts = line.split()
                if len(parts) < 2 or "r" not in parts[1] or "w" not in parts[1]:
                    continue
                lo, hi = (int(x, 16) for x in parts[0].split("-"))
                try:
                    mem.seek(lo)
                    data = mem.read(hi - lo)
                except OSError:
                    errors += 1
                    continue
                n_regions += 1
                n_bytes += len(data)
                found = scan_bytes(data, patterns)
                if found:
                    label = parts[5] if len(parts) > 5 else "[anon]"
                    hits.setdefault(label, set()).update(found)
        return {"regions": n_regions, "bytes": n_bytes, "unreadable_regions": errors,
                "hits": {k: sorted(v) for k, v in hits.items()}}
    return _as_fsuid(uid, snap)


class Tap:
    """A relay between a role's channel end (`upstream`) and a learner: what the learner receives and sends is
    recorded. `plant(pattern, after)` overwrites the start of the first array payload of the `after`-th frame sent to
    the learner (a positive control; the frame stays well-formed)."""

    def __init__(self, upstream):
        self.up = upstream
        self.down, self.learner_end = socket.socketpair()
        self.to_learner, self.from_learner = bytearray(), bytearray()
        self._plant = None
        self._frames = 0
        for src, dst, buf in ((self.up, self.down, self.to_learner), (self.down, self.up, self.from_learner)):
            threading.Thread(target=self._pump, args=(src, dst, buf), daemon=True).start()

    def plant(self, pattern: bytes, after: int = 1) -> None:
        self._plant = (bytes(pattern), int(after))

    def _pump(self, src, dst, buf) -> None:
        import struct
        pending = bytearray()
        while True:
            try:
                chunk = src.recv(1 << 16)
            except OSError:
                return
            if not chunk:
                try:
                    dst.shutdown(socket.SHUT_WR)
                except OSError:
                    pass
                return
            if buf is self.to_learner and self._plant is not None:
                pending += chunk                       # frame-aware only while a plant is pending
                out = bytearray()
                while len(pending) >= 8:
                    hl = struct.unpack("<I", pending[4:8])[0]
                    if len(pending) < 8 + hl:
                        break
                    import json
                    h = json.loads(bytes(pending[8:8 + hl]))
                    total = 8 + hl + sum(int(d["nbytes"]) for d in h.get("arrays", []))
                    if len(pending) < total:
                        break
                    frame = bytearray(pending[:total])
                    del pending[:total]
                    self._frames += 1
                    if self._plant is not None and self._frames >= self._plant[1] and h.get("arrays"):
                        pat = self._plant[0]
                        first = h["arrays"][0]["nbytes"]
                        if first >= len(pat):
                            frame[8 + hl:8 + hl + len(pat)] = pat
                            self._plant = None
                    out += frame
                chunk = bytes(out)
                if self._plant is None and pending:
                    chunk += bytes(pending)
                    pending.clear()
                if not chunk:
                    continue
            buf += chunk
            try:
                dst.sendall(chunk)
            except OSError:
                return

"""The E9 claim-strip helper (INTERFACE_CONTRACTS_v4 6.1-6.2, ruling N17 / Q-E9-1; workstream F).

Decodes c6claim/1 claims from in-world records (or from a dictated symbol stream) through ``evalx.science.claim``'s
parser. It never raises on bad input: every failure is a ``MALFORMED`` result with a reason, so a partial, truncated,
corrupted or interleaved strip becomes a MALFORMED claim (verdict class MALFORMED), never an exception.

**Strip layout (contract 6.1; the interface agreed with WS-N, docs/status/N.json M5.strip_helper_interface_for_WS_F;
the E9 runner calls ``crucible6.artifacts.claims.strip_symbols``):**

* A claim strip is a straight line of cells read from its HEAD cell in facing order: head, head + d, head + 2d, ...
  while the cell is in bounds, holds matter and (after the head) is bonded (>= 1) to the previous cell.
* Records (``cell_record``, L_rec symbols each, written by dictation + INSCRIBE) are concatenated in that order and
  the stream is CUT AT THE FIRST BLANK (0): claim symbols are 1..16 (nibble + 1), never 0, and the claim's last record
  is padded with blanks. A destroyed or unwritten middle record therefore truncates the claim (MALFORMED).
* Worlds whose dictated records carry fewer than L_rec symbols (L_rec % B_s != 0) need ``layout="per_record"``
  (each record's trailing blanks are padding).
* Words = 8 symbols each, little-endian nibbles (``claim.symbols_to_words``); then ``claim.decode_words(words, K)``
  (MAGIC, h, p, rho, lo, hi, n_pre, pre, n_obs, obs, CRC32).
* Record capacity under dictation: the speech FIFO holds ``F = L_rec // B_s`` frames of ``B_s`` symbols, so a record
  carries at most ``F * B_s`` symbols (positions beyond stay 0). ``claim_records`` / ``dictation_frames`` produce the
  per-record chunks and the utterance frames for that layout.

**Interface.**

    from crucible6.artifacts.claimstrip import (decode_claim_symbols, decode_strip, scan_claim_strips,
                                                 claim_records, dictation_frames, to_ledger)
    r = decode_claim_symbols(symbols, K)              # a flat stream (dictated or concatenated records)
    r = decode_strip(state, head, direction, K, book=None)
    rs = scan_claim_strips(state, K, book=None)       # every strip whose head record starts with the MAGIC word
    to_ledger(ledger, r, author=None)                 # evalx.science.ClaimLedger.add with the right arguments
    chunks = claim_records(words, capacity)           # per-record symbol chunks (writer side)
    frames = dictation_frames(chunk, Bs, L_rec)       # utterances so that agent_speech == the record to INSCRIBE

``ClaimStrip`` fields: status ("OK" | "MALFORMED"), reason, claim (``evalx.science.claim.Claim`` or None), words
(list of uint32, or None if the symbols do not form words), symbols, sha256 (``claim_sha256(words)``; for symbol-level
failures the ledger's convention: sha256 of the symbol bytes), head, direction, cells, records (per-cell symbol
lists), authors (agent ids from the record book, ``None`` for records present at the tracker's start), tick (the
latest inscription tick among the strip's records; the claim's collection tick, 6.2), record_ids.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from ..schema import DIRS

MAGIC = 0xC6C1A101


@dataclass
class ClaimStrip:
    status: str
    reason: str | None
    claim: object = None
    words: list | None = None
    symbols: list = field(default_factory=list)
    sha256: str | None = None
    head: tuple | None = None
    direction: int | None = None
    cells: list = field(default_factory=list)
    records: list = field(default_factory=list)
    authors: list = field(default_factory=list)
    tick: int | None = None
    record_ids: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == "OK"

    def to_json(self) -> dict:
        return {"status": self.status, "reason": self.reason, "words": self.words, "symbols": self.symbols,
                "sha256": self.sha256, "head": None if self.head is None else list(self.head),
                "direction": self.direction, "cells": [list(c) for c in self.cells], "authors": self.authors,
                "tick": self.tick, "record_ids": self.record_ids}


def _sym_sha(symbols) -> str:
    return hashlib.sha256(bytes(int(s) & 0xFF for s in symbols)).hexdigest()


def _science():
    from ..evalx.science import claim as cl
    return cl


def _malformed(reason, symbols=(), **kw) -> ClaimStrip:
    return ClaimStrip(status="MALFORMED", reason=str(reason), symbols=[int(s) for s in symbols],
                      sha256=_sym_sha(symbols), **kw)


# ====================================================================== streams
def stream_from_records(records) -> tuple[list | None, str | None]:
    """Concatenate records (each a sequence of L_rec symbols) with their trailing blanks removed. Returns (symbols,
    None) or (None, reason) for a blank inside the data or a blank record before the last data record."""
    chunks = []
    for k, rec in enumerate(records):
        r = [int(v) for v in rec]
        while r and r[-1] == 0:
            r.pop()
        if 0 in r:
            return None, f"blank symbol inside record {k} of the strip"
        chunks.append(r)
    while chunks and not chunks[-1]:
        chunks.pop()                                  # blank records after the claim end the strip
    for k, ch in enumerate(chunks):
        if not ch:
            return None, f"blank record {k} inside the strip (partial strip)"
    return [s for ch in chunks for s in ch], None


def decode_claim_symbols(symbols, K: int, dictated: bool = False, **meta) -> ClaimStrip:
    """A flat symbol stream -> ClaimStrip. ``dictated=True``: silences (0) in a spoken stream are dropped (a pause
    is not a symbol); otherwise a 0 anywhere but at the end is MALFORMED. Never raises."""
    try:
        s = [int(v) for v in symbols]
    except Exception as e:                            # noqa: BLE001 - never raise on input
        return _malformed(f"unreadable symbols: {type(e).__name__}", **meta)
    if dictated:
        s = [v for v in s if v != 0]
    else:
        while s and s[-1] == 0:
            s.pop()
        if 0 in s:
            return _malformed(f"blank symbol inside the stream at {s.index(0)}", s, **meta)
    if not s:
        return _malformed("empty strip (no symbols)", s, **meta)
    try:
        cl = _science()
        words = cl.symbols_to_words(s)
        if isinstance(words, cl.Malformed):
            return _malformed(words.reason, s, **meta)
        c = cl.decode_words(words, int(K))
        sha = cl.claim_sha256(words)
        if isinstance(c, cl.Malformed):
            return ClaimStrip(status="MALFORMED", reason=c.reason, words=[int(w) for w in words], symbols=s,
                              sha256=sha, **meta)
        return ClaimStrip(status="OK", reason=None, claim=c, words=[int(w) for w in words], symbols=s, sha256=sha,
                          **meta)
    except Exception as e:                            # noqa: BLE001 - the decoder must never raise (MALFORMED)
        return _malformed(f"decoder error: {type(e).__name__}: {e}", s, **meta)


# ====================================================================== strips in a world state
def strip_cells(state, head, direction: int, max_cells: int = 256) -> list:
    """head, head + d, ... while in bounds and bonded (>= 1) to the previous cell."""
    B = np.asarray(state["cell_bond"]) if "cell_bond" in state else None
    H, W = np.asarray(state["cell_heat"]).shape
    y, x = int(head[0]), int(head[1])
    if not (0 <= y < H and 0 <= x < W):
        return []
    dy, dx = DIRS[int(direction) % 4]
    cells = [(y, x)]
    while B is not None and len(cells) < max_cells:
        ny, nx = y + dy, x + dx
        if not (0 <= ny < H and 0 <= nx < W):
            break
        if dx == 1:
            s = B[y, x, 0]
        elif dx == -1:
            s = B[ny, nx, 0]
        elif dy == 1:
            s = B[y, x, 1]
        else:
            s = B[ny, nx, 1]
        if int(s) < 1:
            break
        cells.append((ny, nx))
        y, x = ny, nx
    return cells


def _provenance(cells, book):
    if book is None:
        return [], None, []
    rids = [int(book.rid[c]) for c in cells]
    infos = [book.info.get(r) for r in rids if r > 0]
    authors = sorted({e.author for e in infos if e is not None}, key=lambda a: (a is None, a if a is not None else 0))
    ticks = [e.tick for e in infos if e is not None]
    return authors, (max(ticks) if ticks else None), rids


def decode_strip(state, head, direction: int, K: int, book=None, max_cells: int = 256,
                 layout: str = "cut") -> ClaimStrip:
    """Decode the claim on the strip from ``head`` in ``direction``; attach authors / tick from the tracker's record
    book (``TrackerState.book``) when given. Never raises.

    ``layout="cut"`` (default; the agreed E9 interface, ``artifacts.claims.strip_symbols``): cells while in bounds,
    holding matter and bonded to the previous one; records concatenated; cut at the first blank. ``layout=
    "per_record"``: each record's trailing blanks are padding (for worlds whose dictated records carry fewer than
    L_rec symbols, L_rec % B_s != 0); a blank inside a record or a blank record before the last data record is
    MALFORMED."""
    try:
        if "cell_record" not in state:
            return _malformed("no records in this world (v4 cell_record missing)", head=tuple(head),
                              direction=int(direction))
        if layout == "cut":
            from . import claims
            cells = claims.strip_cells(None, state, head, direction)
        else:
            cells = strip_cells(state, head, direction, max_cells)
        recs = [[int(v) for v in np.asarray(state["cell_record"])[c]] for c in cells]
        authors, tick, rids = _provenance(cells, book)
        meta = dict(head=(int(head[0]), int(head[1])), direction=int(direction), cells=cells, records=recs,
                    authors=authors, tick=tick, record_ids=rids)
        if not cells:
            return _malformed("no strip at the head (out of bounds, no matter, or no records)", **meta)
        if layout == "cut":
            flat = [v for r in recs for v in r]
            syms = flat[:flat.index(0)] if 0 in flat else flat
            return decode_claim_symbols(syms, K, **meta)
        syms, why = stream_from_records(recs)
        if syms is None:
            flat = [v for r in recs for v in r]
            return _malformed(why, flat, **meta)
        return decode_claim_symbols(syms, K, **meta)
    except Exception as e:                            # noqa: BLE001
        return _malformed(f"decoder error: {type(e).__name__}: {e}", head=tuple(head), direction=int(direction))


def _starts_with_magic(rec) -> bool:
    r = [int(v) for v in rec[:8]]
    if len(r) < 8 or any(not 1 <= v <= 16 for v in r):
        return False
    return sum((r[i] - 1) << (4 * i) for i in range(8)) == MAGIC


def scan_claim_strips(state, K: int, book=None, layout: str = "cut") -> list:
    """Every strip whose head record starts with the c6claim/1 MAGIC word (6.2 collection). For a head cell bonded
    to several neighbours, every direction is decoded and the OK one is kept (else the longest attempt). Ordered by
    (tick, head). Never raises."""
    out = []
    try:
        if "cell_record" not in state:
            return out
        rec = np.asarray(state["cell_record"])
        H, W = rec.shape[:2]
        for y, x in zip(*np.nonzero(rec.any(-1))):
            if not _starts_with_magic(rec[y, x]):
                continue
            tries = [decode_strip(state, (int(y), int(x)), d, K, book, layout=layout) for d in range(4)]
            okk = [t for t in tries if t.ok]
            best = okk[0] if okk else max(tries, key=lambda t: (len(t.cells), -t.direction))
            out.append(best)
    except Exception as e:                            # noqa: BLE001
        out.append(_malformed(f"scan error: {type(e).__name__}: {e}"))
    out.sort(key=lambda r: (r.tick if r.tick is not None else -1, r.head or (-1, -1)))
    return out


def to_ledger(ledger, r: ClaimStrip, author=None, tick=None) -> dict:
    """Add a decoded strip to ``evalx.science.ClaimLedger`` (author: given, else the strip's single author, else
    'mixed:<ids>'; tick: given, else the strip's tick, else 0)."""
    if author is None:
        a = r.authors
        author = str(a[0]) if len(a) == 1 else ("mixed:" + ",".join(str(v) for v in a) if a else "unknown")
    tick = int(tick if tick is not None else (r.tick if r.tick is not None else 0))
    if r.words is not None:
        return ledger.add(author=str(author), tick=tick, words=r.words)
    return ledger.add(author=str(author), tick=tick, symbols=r.symbols or [0])


# ====================================================================== writer side (layout for inscription)
def claim_records(words_or_claim, capacity: int) -> list:
    """The per-record symbol chunks of a claim strip (each <= ``capacity`` = F * B_s symbols; the head first)."""
    cl = _science()
    words = cl.encode_words(words_or_claim) if isinstance(words_or_claim, cl.Claim) else list(words_or_claim)
    sym = cl.words_to_symbols(words)
    cap = int(capacity)
    if cap < 1:
        raise ValueError("record capacity must be >= 1")
    return [sym[k:k + cap] for k in range(0, len(sym), cap)]


def record_capacity(L_rec: int, Bs: int) -> int:
    """Symbols a dictated record can carry: F * B_s with F = L_rec // B_s frames."""
    return (int(L_rec) // int(Bs)) * int(Bs)


def dictation_frames(chunk, Bs: int, L_rec: int) -> list:
    """Utterance frames (oldest first; F = L_rec // B_s frames of B_s symbols, silence = 0) after which the speaker's
    ``agent_speech`` equals ``chunk`` padded with trailing blanks; INSCRIBE on the following tick writes it."""
    F = int(L_rec) // int(Bs)
    cap = F * int(Bs)
    c = [int(v) for v in chunk]
    if len(c) > cap:
        raise ValueError(f"chunk of {len(c)} symbols exceeds the record capacity {cap}")
    c = c + [0] * (cap - len(c))
    return [c[k * int(Bs):(k + 1) * int(Bs)] for k in range(F)]

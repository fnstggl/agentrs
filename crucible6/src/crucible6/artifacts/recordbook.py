"""Records as artifacts: author and reader attribution (INTERFACE_CONTRACTS_v4 3.5, 3.8; evaluator side only).

A *record* is one cell's non-blank ``cell_record`` (L_rec symbols written by one INSCRIBE). The record book follows
every record from its inscription to its destruction, from states and events only:

* **author**: the agent whose successful INSCRIBE wrote it, the tick, the cell, the exact symbols. The symbols an
  INSCRIBE writes are the inscriber's speech buffer at the START of the tick (ref v4: this tick's utterance enters
  the FIFO after the action), i.e. the previous state's ``agent_speech``; the book keeps it, so a record that is
  overwritten or destroyed within its own tick is still known exactly;
* **readers**: every successful READ (who, when), attributed to the record whose content the reader received
  (``agent_read`` after the tick) at its front cell;
* **motion**: records move with their matter (PUSH; ``events["origin"]``), keeping their id;
* **death**: cleared with their matter (integrity, 5.7), overwritten by a later INSCRIBE, or erased by a blank
  INSCRIBE.

Within one tick, agents act in ``rng.agent_order`` and (M4 families: ``push_pool = False``) sequential PUSHes can
move a record between an INSCRIBE and a READ. The book attributes by content, the origin map and Chebyshev distance
<= 1 from the acting front cell (a sequential push moves content by one cell). If the same cell carries two
candidate records with identical symbols in the same tick, the action order decides; without it (``order=None``)
the read is marked ``ambiguous``. Pass ``order=lambda t: rng.agent_order(np, params["seed"], t, A)`` (evaluator side)
for exact same-tick ordering.

Records emitted per tick (dicts, appended to the tracker's records): ``inscribe``, ``read``, ``record_moved``,
``record_destroyed`` (cause: cleared | overwritten | erased | transient), ``record_unexplained`` (a non-blank record
the events cannot account for; never expected from ref/jaxb states).
"""
from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass, field

import numpy as np

from .spec import INSCRIBE, READ

I64 = np.int64


def content_sha(sym) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(sym), dtype="<i4").tobytes()).hexdigest()


@dataclass
class RecordInfo:
    id: int
    author: int | None                       # None: present at the tracker's first state (setup) or unexplained
    tick: int                                # tick boundary at which it first existed (inscription tick + 1)
    cell: tuple                              # where it was written (or first seen)
    content: tuple                           # the L_rec symbols
    n_symbols: int
    sha: str
    readers: list = field(default_factory=list)      # [(tick, agent)]
    moves: int = 0
    cell_now: tuple | None = None
    destroyed: dict | None = None            # {"tick", "cause", "by"}

    def to_json(self) -> dict:
        d = dataclasses.asdict(self)
        d["cell"] = list(self.cell)
        d["content"] = list(self.content)
        d["readers"] = [list(r) for r in self.readers]
        d["cell_now"] = None if self.cell_now is None else list(self.cell_now)
        return d

    @classmethod
    def from_json(cls, d: dict) -> "RecordInfo":
        d = dict(d)
        d["cell"] = tuple(d["cell"])
        d["content"] = tuple(int(x) for x in d["content"])
        d["readers"] = [tuple(int(x) for x in r) for r in d["readers"]]
        d["cell_now"] = None if d["cell_now"] is None else tuple(d["cell_now"])
        return cls(**d)


@dataclass(frozen=True)
class BookState:
    rid: np.ndarray                          # int64 [H, W] record id per cell (0 = blank)
    rec: np.ndarray                          # int32 [H, W, L] cell_record at the last tick boundary
    speech: np.ndarray | None                # int32 [A, L] agent_speech at the last tick boundary
    next_rid: int
    info: dict                               # rid -> RecordInfo (copy on write)


def _cheb(a, b) -> int:
    return max(abs(int(a[0]) - int(b[0])), abs(int(a[1]) - int(b[1])))


def book_init(state, t: int) -> tuple[BookState, list]:
    rec = np.asarray(state["cell_record"]).astype(np.int32)
    H, W, L = rec.shape
    rid = np.zeros((H, W), I64)
    info, out, nid = {}, [], 1
    for y, x in zip(*np.nonzero(rec.any(-1))):
        c = (int(y), int(x))
        sym = tuple(int(v) for v in rec[c])
        info[nid] = RecordInfo(id=nid, author=None, tick=t, cell=c, content=sym,
                               n_symbols=sum(1 for v in sym if v), sha=content_sha(sym), cell_now=c)
        rid[c] = nid
        out.append({"tick": t, "kind": "inscribe", "record_id": nid, "author": None, "cell": list(c),
                    "n_symbols": info[nid].n_symbols, "sha": info[nid].sha, "init": True})
        nid += 1
    sp = np.asarray(state["agent_speech"]).astype(np.int32) if "agent_speech" in state else None
    return BookState(rid=rid, rec=rec.copy(), speech=None if sp is None else sp.copy(), next_rid=nid, info=info), out


def book_step(bs: BookState, state, events, spec, order=None) -> tuple[BookState, list]:
    """One tick: ``state`` is the state after the transition whose events are ``events``."""
    t = int(state["tick"])
    final = np.asarray(state["cell_record"]).astype(np.int32)
    H, W, L = final.shape
    ev = events or {}
    o = ev.get("origin")
    o = np.arange(H * W, dtype=I64) if o is None else np.asarray(o).astype(I64).reshape(-1)
    nonblank = final.any(-1)
    info = dict(bs.info)
    copied: set = set()
    out: list = []

    def mut(r):
        if r not in copied:
            e = info[r]
            info[r] = dataclasses.replace(e, readers=list(e.readers))
            copied.add(r)
        return info[r]

    def lin(c):
        return int(c[0]) * W + int(c[1])

    def cell(i):
        return (i // W, i % W)
    rid_prev = bs.rid.reshape(-1)
    rec_prev = bs.rec.reshape(H * W, L)
    # 1. records carried through the tick (same symbols at the content's tick-start location)
    final_id = np.zeros((H, W), I64)
    src = {}
    for y, x in zip(*np.nonzero(nonblank)):
        c = (int(y), int(x))
        s = int(o[lin(c)])
        src[c] = s
        if s >= 0 and rid_prev[s] > 0 and np.array_equal(rec_prev[s], final[c]):
            final_id[c] = rid_prev[s]
    # 2. this tick's actions, in action order
    A = spec.A
    acts, ok = ev.get("actions"), ev.get("ok")
    front = ev.get("act_front")
    seq = list(range(A)) if order is None else [int(i) for i in order]
    rank = {i: k for k, i in enumerate(seq)}
    inscr, reads = [], []
    if acts is not None and ok is not None and front is not None:
        for i in seq:
            if not int(ok[i]):
                continue
            kind = spec.decode(int(acts[i]))[0]
            f = (int(front[i][0]), int(front[i][1]))
            if kind == INSCRIBE:
                inscr.append((i, f))
            elif kind == READ:
                reads.append((i, f))
    destroyed_now: dict = {}
    writes: dict = {}                          # front cell -> [(agent, rid or None for an erase)] in action order
    new_ids = []
    n_ev = ev.get("inscribed")
    for j, f in inscr:
        content = None if bs.speech is None else tuple(int(v) for v in bs.speech[j])
        if content is not None and n_ev is not None and sum(1 for v in content if v) != int(n_ev[j]):
            content = None                     # the stored buffer disagrees with the event: not the start-of-tick state
        if content is None:                    # no speech buffer known: take what ended up at f (or next to it)
            got = [c for c in src if src[c] == lin(f)] if spec.in_bounds(*f) else []
            c0 = f if spec.in_bounds(*f) and final[f].any() else (got[0] if got else None)
            content = tuple(int(v) for v in final[c0]) if c0 is not None else tuple([0] * L)
        if not any(content):                   # blank buffer: erases the record at f
            writes.setdefault(f, []).append((j, None))
            continue
        r = bs.next_rid + len(new_ids)
        info[r] = RecordInfo(id=r, author=int(j), tick=t, cell=f, content=content,
                             n_symbols=sum(1 for v in content if v), sha=content_sha(content), cell_now=None)
        copied.add(r)
        new_ids.append(r)
        writes.setdefault(f, []).append((j, r))
        out.append({"tick": t, "kind": "inscribe", "record_id": r, "author": int(j), "cell": list(f),
                    "n_symbols": info[r].n_symbols, "sha": info[r].sha})
    # earlier writes at the same cell are overwritten / erased by later ones within the tick
    for f, ws in writes.items():
        for (j1, r1), (j2, r2) in zip(ws, ws[1:]):
            if r1 is not None:
                destroyed_now[r1] = {"tick": t, "cause": "overwritten" if r2 is not None else "erased", "by": int(j2)}
        if rid_prev[lin(f)] > 0 and spec.in_bounds(*f):
            j_first, r_first = ws[0]
            destroyed_now.setdefault(int(rid_prev[lin(f)]), {
                "tick": t, "cause": "overwritten" if r_first is not None else "erased", "by": int(j_first)})
    # place the surviving (last) inscription of every written cell
    for f, ws in writes.items():
        j, r = ws[-1]
        if r is None:
            continue
        content = info[r].content
        cands = [c for c in src if np.array_equal(final[c], content) and
                 (c == f or src[c] == lin(f) or _cheb(c, f) <= 1)]
        cands.sort(key=lambda c: (0 if (c == f or src[c] == lin(f)) else 1, c))
        if cands:
            c = cands[0]
            prev = int(final_id[c])
            if prev and prev != r:
                destroyed_now.setdefault(prev, {"tick": t, "cause": "overwritten", "by": int(j)})
            final_id[c] = r
            mut(r).cell_now = c
        else:
            destroyed_now.setdefault(r, {"tick": t, "cause": "transient", "by": None})
    # 3. reads: the record whose symbols the reader received, at (or pushed next to) its front cell
    agent_read = np.asarray(state["agent_read"]) if "agent_read" in state else None
    for i, f in reads:
        got = None if agent_read is None else tuple(int(v) for v in agent_read[i])
        cands = []
        for f2, ws in writes.items():
            if _cheb(f2, f) > 1:
                continue
            for j, r in ws:
                if r is not None and info[r].content == got and (order is None or rank[j] < rank[i]):
                    cands.append((0 if f2 == f else 1, rank[j], r))
        pre = []
        for y in range(max(0, f[0] - 1), min(H, f[0] + 2)):
            for x in range(max(0, f[1] - 1), min(W, f[1] + 2)):
                s = y * W + x
                if rid_prev[s] > 0 and got is not None and tuple(int(v) for v in rec_prev[s]) == got:
                    pre.append((0 if (y, x) == f else 1, s, int(rid_prev[s])))
        rid_read, ambiguous = None, False
        if cands:
            cands.sort(key=lambda c: (c[0], -c[1]))          # same cell first, then the latest earlier writer
            rid_read = cands[0][2]
            ambiguous = order is None and bool(pre)
        elif pre:
            pre.sort()
            rid_read = pre[0][2]
            ambiguous = len(pre) > 1 and pre[0][0] == pre[1][0]
        rec_out = {"tick": t, "kind": "read", "reader": int(i), "cell": list(f), "record_id": rid_read,
                   "ambiguous": bool(ambiguous)}
        if rid_read is not None:
            e = mut(rid_read)
            e.readers.append((t, int(i)))
            rec_out.update(author=e.author, inscribed_tick=e.tick, sha=e.sha, n_symbols=e.n_symbols)
        else:
            rec_out.update(author=None, unattributed=True)
        out.append(rec_out)
    # 4. destruction and motion
    alive_final = {int(v) for v in np.unique(final_id) if v > 0}
    for r, d in destroyed_now.items():
        if r in alive_final:
            continue
        e = mut(r)
        if e.destroyed is None:
            e.destroyed = d
            e.cell_now = None
            out.append({"tick": t, "kind": "record_destroyed", "record_id": int(r), "author": e.author, **d})
    for s in np.flatnonzero(rid_prev > 0):
        r = int(rid_prev[s])
        if r in alive_final or r in destroyed_now:
            continue
        e = mut(r)
        if e.destroyed is None:
            near = [(rank[ws[-1][0]], ws[-1][0]) for f2, ws in writes.items() if _cheb(f2, cell(int(s))) <= 1]
            if near:                           # pushed next to a written cell and overwritten there (inferred)
                e.destroyed = {"tick": t, "cause": "overwritten", "by": int(max(near)[1]), "inferred": True}
            else:                              # its matter is gone (integrity 5.7 clears the record)
                e.destroyed = {"tick": t, "cause": "cleared", "by": None}
            e.cell_now = None
            out.append({"tick": t, "kind": "record_destroyed", "record_id": r, "author": e.author,
                        **e.destroyed})
    for c in zip(*np.nonzero(final_id > 0)):
        c = (int(c[0]), int(c[1]))
        r = int(final_id[c])
        e = info[r]
        if r not in new_ids and e.cell_now != c:
            e = mut(r)
            out.append({"tick": t, "kind": "record_moved", "record_id": r, "author": e.author,
                        "from": list(e.cell_now) if e.cell_now else None, "to": list(c)})
            e.moves += 1
            e.cell_now = c
    # 5. non-blank records no event accounts for
    nid = bs.next_rid + len(new_ids)
    for c in zip(*np.nonzero(nonblank & (final_id == 0))):
        c = (int(c[0]), int(c[1]))
        sym = tuple(int(v) for v in final[c])
        info[nid] = RecordInfo(id=nid, author=None, tick=t, cell=c, content=sym, n_symbols=sum(1 for v in sym if v),
                               sha=content_sha(sym), cell_now=c)
        copied.add(nid)
        final_id[c] = nid
        out.append({"tick": t, "kind": "record_unexplained", "record_id": nid, "cell": list(c), "sha": info[nid].sha})
        nid += 1
    sp = np.asarray(state["agent_speech"]).astype(np.int32) if "agent_speech" in state else None
    return BookState(rid=final_id, rec=final.copy(), speech=None if sp is None else sp.copy(), next_rid=nid,
                     info=info), out


def book_to_json(bs: BookState) -> dict:
    return {"next_rid": int(bs.next_rid), "info": [bs.info[k].to_json() for k in sorted(bs.info)],
            "L": int(bs.rec.shape[-1]), "A": None if bs.speech is None else int(bs.speech.shape[0])}


def book_arrays(bs: BookState) -> list:
    arrs = [np.ascontiguousarray(bs.rid, dtype="<i8"), np.ascontiguousarray(bs.rec, dtype="<i4")]
    if bs.speech is not None:
        arrs.append(np.ascontiguousarray(bs.speech, dtype="<i4"))
    return arrs


def book_from(head: dict, data: bytes, off: int, H: int, W: int) -> tuple[BookState, int]:
    L = int(head["L"])
    rid = np.frombuffer(data, "<i8", H * W, off).reshape(H, W).astype(I64)
    off += 8 * H * W
    rec = np.frombuffer(data, "<i4", H * W * L, off).reshape(H, W, L).astype(np.int32)
    off += 4 * H * W * L
    speech = None
    if head.get("A") is not None:
        A = int(head["A"])
        speech = np.frombuffer(data, "<i4", A * L, off).reshape(A, L).astype(np.int32)
        off += 4 * A * L
    info = {int(d["id"]): RecordInfo.from_json(d) for d in head["info"]}
    return BookState(rid=rid, rec=rec, speech=speech, next_rid=int(head["next_rid"]), info=info), off


def readers_of(bs: BookState, rid: int) -> list:
    return list(bs.info[rid].readers) if rid in bs.info else []


def records_by_author(bs: BookState) -> dict:
    out: dict = {}
    for r, e in bs.info.items():
        out.setdefault(e.author, []).append(r)
    return out

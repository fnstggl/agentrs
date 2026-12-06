"""Artifact identity and lineage across ticks (INTERFACE_CONTRACTS_v2 6.3; ruling L4: evaluator side only).

    tr = Tracker(spec)                       # spec = ArtifactSpec.from_config(cfg)
    ts = tr.init(state0)                     # pre-existing components -> `create` records with no builders
    ts, records = tr.step(ts, state1, events_0_to_1)
    tr.summary(ts, state1) -> {id: {...}};  footprint(ts, id, part=None) -> bool[H, W]

The tracker is a pure function ``(TrackerState, state_{t+1}, events_t) -> (TrackerState', records)``: it never
mutates its inputs, the world transition never reads it, and it gives identical results from either backend's
states. Per tick (contract 6.3):

1. advect the previous ids through the PUSH motion map ``events["origin"]`` (identity when absent);
2. each previous id p goes to the component holding most of its advected cells (``heir``; ties: smallest canonical
   label) -- "a split keeps the id on the larger part";
3. components in increasing canonical label: inheriting ids I non-empty -> ``id = min I`` ("a merge keeps the older
   id", a ``merge`` record when |I| > 1); otherwise a fresh id (``split`` if the component holds fragments of
   previous artifacts, else ``create``);
4. previous ids with no heir -> ``dissolve``;
5. ``part`` (the id of the artifact a cell's content first belonged to) is carried along, new cells take the
   component's id;
6. attribution of this tick's successful actions at ``events["act_front"]``: ATTACH/DETACH/RELEASE/GRASP/MARK are
   ``modify`` (builders), ACTIVATE/EXEC are ``use`` on the front cell's artifact, PUSH is ``use`` on the artifact at
   front + DIRS[act_dir] (where the pushed content now is).

Documented readings beyond the contract text (status F.json):

* record ``tick`` = the tick of ``state_{t+1}`` (the first tick boundary at which the new configuration exists);
* ATTACH/DETACH attribution looks at both endpoints of the target edge (f, then g), and a DETACH/GRASP that leaves
  neither endpoint in an artifact is credited to the artifact the content belonged to before the tick (so taking
  an artifact apart is attributed to it rather than lost);
* ``merge`` and ``create`` records carry the agents whose ATTACH (or MARK) acted on the component this tick (the
  incorporating agents, needed for reuse in 6.5);
* a component that inherits an id AND receives fragments of other artifacts (whose heir is elsewhere) emits an
  ``acquire`` record listing those fragment parents (lineage completeness; not in the contract's record list).
"""
from __future__ import annotations

import dataclasses
import hashlib
import io
import json
from dataclasses import dataclass, field

import numpy as np

from . import recordbook as rb
from .labelling import labels_of
from .spec import ATTACH, BUILD_KINDS, DETACH, DIRS, GRASP, INSCRIBE, MARK, PUSH, READ, USE_KINDS, ArtifactSpec

I64 = np.int64
TRACKER_FORMAT = "crucible6.artifacts.tracker/1"
TRACKER_FORMAT_2 = "crucible6.artifacts.tracker/2"      # + the record book (v4 worlds)


@dataclass
class ArtifactInfo:
    """Lineage of one artifact id (ids are never reused)."""
    id: int
    created: int                              # tick at which the id first exists
    origin: str                               # "init" | "create" | "split"
    parents: tuple = ()                       # split: ids whose fragments formed it
    absorbed: tuple = ()                      # ids absorbed by merges into this id, in order
    acquired: tuple = ()                      # ids whose fragments joined it while their heir was elsewhere
    merged_into: int | None = None
    merged_at: int | None = None
    incorporated_by: dict = field(default_factory=dict)   # agents whose ATTACH merged this id into another
    builders_at_merge: dict = field(default_factory=dict)
    dissolved: int | None = None
    builders: dict = field(default_factory=dict)          # agent -> successful modify actions
    users: dict = field(default_factory=dict)             # agent -> successful use actions

    def alive(self) -> bool:
        return self.merged_into is None and self.dissolved is None

    def to_json(self) -> dict:
        d = dataclasses.asdict(self)
        for k in ("incorporated_by", "builders_at_merge", "builders", "users"):
            d[k] = {str(a): int(n) for a, n in sorted(d[k].items())}
        for k in ("parents", "absorbed", "acquired"):
            d[k] = [int(v) for v in d[k]]
        return d

    @classmethod
    def from_json(cls, d: dict) -> "ArtifactInfo":
        d = dict(d)
        for k in ("incorporated_by", "builders_at_merge", "builders", "users"):
            d[k] = {int(a): int(n) for a, n in d[k].items()}
        for k in ("parents", "absorbed", "acquired"):
            d[k] = tuple(int(v) for v in d[k])
        return cls(**d)


@dataclass(frozen=True)
class TrackerState:
    art: np.ndarray                           # int64 [H, W] persistent id, 0 = none
    part: np.ndarray                          # int64 [H, W] id the cell's content first belonged to, 0 = none
    next_id: int
    tick: int
    info: dict                                # id -> ArtifactInfo (treated as immutable; copied on write)
    init_records: tuple = ()
    book: object = None                       # recordbook.BookState (v4 worlds with cell_record), else None

    # ------------------------------------------------------------------ canonical serialisation (E12 resume)
    def to_bytes(self) -> bytes:
        H, W = self.art.shape
        head = {"format": TRACKER_FORMAT if self.book is None else TRACKER_FORMAT_2, "H": H, "W": W,
                "next_id": int(self.next_id), "tick": int(self.tick),
                "info": [self.info[k].to_json() for k in sorted(self.info)]}
        if self.book is not None:
            head["book"] = rb.book_to_json(self.book)
        hb = json.dumps(head, sort_keys=True, separators=(",", ":")).encode()
        buf = io.BytesIO()
        buf.write(len(hb).to_bytes(8, "little"))
        buf.write(hb)
        buf.write(np.ascontiguousarray(self.art, dtype="<i8").tobytes())
        buf.write(np.ascontiguousarray(self.part, dtype="<i8").tobytes())
        if self.book is not None:
            for a in rb.book_arrays(self.book):
                buf.write(a.tobytes())
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, data: bytes) -> "TrackerState":
        n = int.from_bytes(data[:8], "little")
        head = json.loads(data[8:8 + n].decode())
        if head.get("format") not in (TRACKER_FORMAT, TRACKER_FORMAT_2):
            raise ValueError(f"not a tracker state: {head.get('format')!r}")
        H, W = int(head["H"]), int(head["W"])
        off = 8 + n
        art = np.frombuffer(data, "<i8", H * W, off).reshape(H, W).astype(I64)
        part = np.frombuffer(data, "<i8", H * W, off + 8 * H * W).reshape(H, W).astype(I64)
        info = {int(d["id"]): ArtifactInfo.from_json(d) for d in head["info"]}
        book = None
        if head["format"] == TRACKER_FORMAT_2:
            book, _ = rb.book_from(head["book"], data, off + 16 * H * W, H, W)
        return cls(art=art, part=part, next_id=int(head["next_id"]), tick=int(head["tick"]), info=info, book=book)

    def sha256(self) -> str:
        return hashlib.sha256(self.to_bytes()).hexdigest()

    def live_ids(self) -> list[int]:
        return sorted(int(v) for v in np.unique(self.art) if v > 0)


# ====================================================================== shape hash (copy detection, 6.3 step 7)
def shape_hash(state, mask: np.ndarray) -> str:
    """sha256 of the component's canonical relative layout: rows (dy, dx, matter[K], bond E, bond S, mark[, record
    symbols L_rec]) from its min corner, sorted, minimised over the 4 rotations (contract 6.3 step 7; v4 3.8: records
    included, so a copied inscription has the same hash). Translation and rotation invariant; sensitive to
    composition, bond strengths, marks and records. States without ``cell_record`` hash exactly as before."""
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return hashlib.sha256(b"").hexdigest()
    m = np.asarray(state["cell_matter"])[ys, xs].astype(I64)
    mk = np.asarray(state["cell_mark"])[ys, xs].astype(I64) if "cell_mark" in state else np.zeros(ys.size, I64)
    rc = np.asarray(state["cell_record"])[ys, xs].astype(I64) if "cell_record" in state else None
    B = np.asarray(state["cell_bond"]) if "cell_bond" in state else None
    H, W = mask.shape
    edges = []
    if B is not None:
        for y, x in zip(ys.tolist(), xs.tolist()):
            if x + 1 < W and mask[y, x + 1] and B[y, x, 0] > 0:
                edges.append(((y, x), (y, x + 1), int(B[y, x, 0])))
            if y + 1 < H and mask[y + 1, x] and B[y, x, 1] > 0:
                edges.append(((y, x), (y + 1, x), int(B[y, x, 1])))
    best = None
    pts = list(zip(ys.tolist(), xs.tolist()))
    for rot in range(4):
        def r(p, k=rot):
            y, x = p
            for _ in range(k):
                y, x = x, -y
            return y, x
        rp = [r(p) for p in pts]
        oy, ox = min(p[0] for p in rp), min(p[1] for p in rp)
        pos = {p: (q[0] - oy, q[1] - ox) for p, q in zip(pts, rp)}
        bonds = {}
        for a, b, s in edges:
            pa, pb = pos[a], pos[b]
            own, oth = (pa, pb) if pa < pb else (pb, pa)
            ch = 0 if own[0] == oth[0] else 1
            bonds[(own, ch)] = s
        rows = []
        for i, p in enumerate(pts):
            q = pos[p]
            row = (q[0], q[1], *m[i].tolist(), bonds.get((q, 0), 0), bonds.get((q, 1), 0), int(mk[i]))
            rows.append(row if rc is None else row + tuple(rc[i].tolist()))
        rows.sort()
        blob = np.asarray(rows, dtype="<i8").tobytes()
        if best is None or blob < best:
            best = blob
    return hashlib.sha256(best).hexdigest()


def describe(state, mask: np.ndarray, with_shape: bool = True) -> dict:
    """size, bond units, composition, marked cells, bounding box and shape hash of a set of cells."""
    n = int(mask.sum())
    out = {"size": n}
    if "cell_bond" in state:
        B = np.asarray(state["cell_bond"]).astype(I64)
        out["bond_units"] = int(B[mask].sum())
    else:
        out["bond_units"] = 0
    out["composition"] = np.asarray(state["cell_matter"])[mask].astype(I64).sum(0).tolist()
    out["marks"] = int((np.asarray(state["cell_mark"])[mask] > 0).sum()) if "cell_mark" in state else 0
    if "cell_record" in state:
        rec = np.asarray(state["cell_record"])[mask]
        out["records"] = int((rec != 0).any(-1).sum())
        out["record_symbols"] = int((rec != 0).sum())
    if n:
        ys, xs = np.nonzero(mask)
        out["bbox"] = [int(ys.min()), int(xs.min()), int(ys.max()), int(xs.max())]
    else:
        out["bbox"] = None
    if with_shape:
        out["shape_hash"] = shape_hash(state, mask)
    return out


# ====================================================================== the tracker
class Tracker:
    def __init__(self, spec_or_cfg, order=None):
        """``order``: optional ``tick -> agent order`` (e.g. ``lambda t: rng.agent_order(np, params["seed"], t, A)``,
        evaluator side) used by the record book to order same-tick INSCRIBE / READ on the same cell exactly."""
        self.spec = spec_or_cfg if isinstance(spec_or_cfg, ArtifactSpec) else ArtifactSpec.from_config(spec_or_cfg)
        self.order = order

    # ------------------------------------------------------------------ init
    def init(self, state) -> TrackerState:
        """Label the pre-existing components of ``state`` as artifacts (``create`` records with no builders,
        available as ``ts.init_records``)."""
        H, W = self.spec.H, self.spec.W
        L = labels_of(state)
        if L.shape != (H, W):
            raise ValueError(f"state grid {L.shape} != spec ({H}, {W})")
        t = int(state["tick"])
        art = np.zeros((H, W), I64)
        info, records = {}, []
        nid = 1
        for lab in np.unique(L[L >= 0]).tolist():
            C = L == lab
            art[C] = nid
            info[nid] = ArtifactInfo(id=nid, created=t, origin="init")
            records.append({"tick": t, "kind": "create", "id": nid, "parents": [], "absorbed": [], "agents": {},
                            "init": True, **describe(state, C)})
            nid += 1
        book = None
        if "cell_record" in state:                            # v4: the record book (authors, readers, motion)
            book, brec = rb.book_init(state, t)
            records.extend(brec)
        return TrackerState(art=art, part=art.copy(), next_id=nid, tick=t, info=info, init_records=tuple(records),
                            book=book)

    # ------------------------------------------------------------------ step
    def step(self, ts: TrackerState, state, events) -> tuple[TrackerState, list[dict]]:
        sp = self.spec
        H, W = sp.H, sp.W
        t = int(state["tick"])
        o = events.get("origin") if events is not None else None
        if o is None:
            P, Q = ts.art, ts.part
        else:
            o = np.asarray(o).astype(I64).reshape(-1)
            src = np.clip(o, 0, None)
            P = np.where(o >= 0, ts.art.reshape(-1)[src], 0).reshape(H, W)
            Q = np.where(o >= 0, ts.part.reshape(-1)[src], 0).reshape(H, W)
        L = labels_of(state)
        sup = L >= 0
        comps = np.unique(L[sup])                                 # increasing canonical label

        # n(p, kappa) and heir(p): most advected cells, ties -> smallest label
        sel = sup & (P > 0)
        heir: dict[int, int] = {}
        present: dict[int, set] = {}
        if sel.any():
            pairs, cnt = np.unique(np.stack([P[sel], L[sel]], 1), axis=0, return_counts=True)
            best: dict[int, tuple] = {}
            for (p, lab), n in zip(pairs.tolist(), cnt.tolist()):
                present.setdefault(lab, set()).add(p)
                key = (-n, lab)
                if p not in best or key < best[p]:
                    best[p] = key
            heir = {p: k[1] for p, k in best.items()}
        inherit: dict[int, list] = {}
        for p, lab in heir.items():
            inherit.setdefault(lab, []).append(p)

        # attribution (computed against the new ids, so done after id assignment below)
        info = dict(ts.info)
        copied: set = set()

        def mut(aid: int) -> ArtifactInfo:
            if aid not in copied:
                e = info[aid]
                info[aid] = dataclasses.replace(e, incorporated_by=dict(e.incorporated_by),
                                                builders_at_merge=dict(e.builders_at_merge),
                                                builders=dict(e.builders), users=dict(e.users))
                copied.add(aid)
            return info[aid]

        nid = int(ts.next_id)
        lab2id: dict[int, int] = {}
        structural = []                                           # (lab, kind, aid, extra)
        for lab in comps.tolist():
            I = sorted(inherit.get(lab, ()))
            frag = sorted(present.get(lab, set()) - set(I))
            if I:
                aid = I[0]
                if len(I) > 1:
                    structural.append((lab, "merge", aid, {"absorbed": I[1:]}))
                if frag:
                    structural.append((lab, "acquire", aid, {"parents": frag}))
            else:
                aid = nid
                nid += 1
                structural.append((lab, "split" if frag else "create", aid, {"parents": frag}))
            lab2id[lab] = aid
        new_art = np.zeros((H, W), I64)
        if comps.size:
            ids = np.asarray([lab2id[lab] for lab in comps.tolist()], I64)
            new_art[sup] = ids[np.searchsorted(comps, L[sup])]
        new_part = np.where(sup, np.where(Q > 0, Q, new_art), 0)

        # attribution of successful actions (6.3 step 6)
        modify: dict[int, dict] = {}
        use: dict[int, dict] = {}
        attachers: dict[int, dict] = {}
        ev = events or {}
        acts, ok = ev.get("actions"), ev.get("ok")
        front, adir = ev.get("act_front"), ev.get("act_dir")
        inv = {}                                          # tick-start location -> final cell (moved content)
        if o is not None:
            for c_lin in np.flatnonzero(o >= 0):
                if int(o[c_lin]) != int(c_lin):
                    inv[int(o[c_lin])] = (int(c_lin) // W, int(c_lin) % W)
        if acts is not None and ok is not None and front is not None:
            acts, ok, front = np.asarray(acts), np.asarray(ok), np.asarray(front)
            adir = np.asarray(adir) if adir is not None else None
            for i in range(sp.A):
                if not int(ok[i]):
                    continue
                kind, arg = sp.decode(int(acts[i]))
                if kind not in BUILD_KINDS and kind not in USE_KINDS:
                    continue
                f = (int(front[i][0]), int(front[i][1]))
                if not sp.in_bounds(*f):
                    continue
                d = int(adir[i]) if adir is not None else -1
                if kind == PUSH:
                    if d < 0:
                        continue
                    cands = [(f[0] + DIRS[d][0], f[1] + DIRS[d][1])]
                elif kind in (ATTACH, DETACH) and d >= 0:
                    cands = [f, sp.edge_target(f, d, arg)]
                else:
                    cands = [f]
                # content that was at f and was pushed away this tick (records follow their matter, v4 3.5)
                cands += [inv[c[0] * W + c[1]] for c in list(cands) if (c[0] * W + c[1]) in inv]
                cands = [c for c in cands if sp.in_bounds(*c)]
                aid = next((int(new_art[c]) for c in cands if new_art[c] > 0), 0)
                if aid == 0 and kind in (DETACH, GRASP, READ, INSCRIBE):
                    aid = next((int(P[c]) for c in cands if P[c] > 0), 0)
                if aid == 0:
                    continue
                tgt = modify if kind in BUILD_KINDS else use
                tgt.setdefault(aid, {})
                tgt[aid][i] = tgt[aid].get(i, 0) + 1
                if kind in (ATTACH, MARK, INSCRIBE):
                    attachers.setdefault(aid, {})
                    attachers[aid][i] = attachers[aid].get(i, 0) + 1

        # records + lineage updates
        records = []
        for lab, kind, aid, extra in structural:
            C = L == lab
            agents = attachers.get(aid, {})
            rec = {"tick": t, "kind": kind, "id": aid, "parents": extra.get("parents", []),
                   "absorbed": extra.get("absorbed", []), "agents": {int(a): int(n) for a, n in agents.items()},
                   **describe(state, C)}
            records.append(rec)
            if kind in ("create", "split"):
                info[aid] = ArtifactInfo(id=aid, created=t, origin=kind, parents=tuple(rec["parents"]))
                copied.add(aid)
            elif kind == "merge":
                e = mut(aid)
                e.absorbed = tuple(e.absorbed) + tuple(rec["absorbed"])
                for q in rec["absorbed"]:
                    eq = mut(q)
                    eq.merged_into, eq.merged_at = aid, t
                    eq.incorporated_by = {int(a): int(n) for a, n in agents.items()}
                    eq.builders_at_merge = dict(eq.builders)
            elif kind == "acquire":
                e = mut(aid)
                e.acquired = tuple(e.acquired) + tuple(rec["parents"])
        prev_ids = set(int(v) for v in np.unique(P) if v > 0) | set(ts.live_ids())
        for p in sorted(prev_ids - set(heir)):
            if p in info and info[p].alive():
                records.append({"tick": t, "kind": "dissolve", "id": p, "parents": [], "absorbed": [], "agents": {},
                                "size": 0, "bond_units": 0, "composition": [0] * sp.K, "marks": 0, "bbox": None,
                                "shape_hash": None})
                mut(p).dissolved = t
        cache: dict[int, dict] = {}
        for kind, table in (("modify", modify), ("use", use)):
            for aid in sorted(table):
                agents = {int(a): int(n) for a, n in sorted(table[aid].items())}
                e = mut(aid)
                book = e.builders if kind == "modify" else e.users
                for a, n in agents.items():
                    book[a] = book.get(a, 0) + n
                if aid not in cache:
                    C = new_art == aid
                    cache[aid] = describe(state, C) if C.any() else {
                        "size": 0, "bond_units": 0, "composition": [0] * sp.K, "marks": 0, "bbox": None,
                        "shape_hash": None}
                records.append({"tick": t, "kind": kind, "id": aid, "parents": [], "absorbed": [], "agents": agents,
                                **cache[aid]})
        book = ts.book
        if book is not None and "cell_record" in state:
            order = None if self.order is None else self.order(t - 1)
            book, brec = rb.book_step(book, state, events, sp, order=order)
            records.extend(brec)
        return TrackerState(art=new_art, part=new_part, next_id=nid, tick=t, info=info, book=book), records

    # ------------------------------------------------------------------ queries
    def summary(self, ts: TrackerState, state) -> dict:
        out = {}
        for aid in ts.live_ids():
            C = ts.art == aid
            e = ts.info[aid]
            out[aid] = {**describe(state, C), "created": e.created, "origin": e.origin, "parents": list(e.parents),
                        "absorbed": list(e.absorbed), "acquired": list(e.acquired),
                        "builders": dict(sorted(e.builders.items())), "users": dict(sorted(e.users.items())),
                        "parts": sorted(int(v) for v in np.unique(ts.part[C]) if v > 0)}
        return out


def subtree(ts: TrackerState, aid: int) -> set:
    """``aid`` and every id absorbed into it, transitively (the ids whose content a merged composite carries)."""
    out, stack = set(), [int(aid)]
    while stack:
        a = stack.pop()
        if a in out:
            continue
        out.add(a)
        e = ts.info.get(a)
        if e is not None:
            stack.extend(int(q) for q in e.absorbed)
    return out


def root_of(ts: TrackerState, aid: int) -> int:
    """The live id that now carries ``aid``'s content (follows merges; returns aid if it is alive or dissolved)."""
    a = int(aid)
    seen = set()
    while a in ts.info and ts.info[a].merged_into is not None and a not in seen:
        seen.add(a)
        a = int(ts.info[a].merged_into)
    return a


def footprint(ts: TrackerState, aid: int, part: int | None = None, exact_part: bool = False) -> np.ndarray:
    """bool [H, W] removal footprint (contract 6.4): ``art == aid``; with ``part`` = b, only the cells whose content
    came from b. By default b's whole subtree counts (b's own cells plus anything b had absorbed before it was
    incorporated), which equals the contract's ``part == b`` whenever b never absorbed anything; ``exact_part``
    uses ``part == b`` literally."""
    F = ts.art == int(aid)
    if part is None:
        return F
    if exact_part:
        return F & (ts.part == int(part))
    ids = np.asarray(sorted(subtree(ts, part)), I64)
    return F & np.isin(ts.part, ids)


def track_sequence(spec, states, events_list) -> tuple[TrackerState, list[dict]]:
    """Track a recorded sequence: ``states[0]`` initialises, ``events_list[k]`` is the transition states[k] ->
    states[k+1]. Returns the final tracker state and all records (init records first)."""
    tr = Tracker(spec)
    ts = tr.init(states[0])
    recs = list(ts.init_records)
    for s, ev in zip(states[1:], events_list):
        ts, r = tr.step(ts, s, ev)
        recs.extend(r)
    return ts, recs

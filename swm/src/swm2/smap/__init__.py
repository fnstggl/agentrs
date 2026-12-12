"""``swm2.smap``: a structural environment map -- a typed, incrementally learned graph of applications, resources /
views, operations / controls, entity types, relations and transitions, built only from what the agent observes, with
a query + planning interface. Not the statistical predictor (``swm2.wm``) and not the per-service text digest
(``swm2.map``).

    model.py     the graph, evidence / confidence, the incremental learner, state split detection
    adapters.py  raw step -> normalised event (API calls, screens, plain tools); response envelopes by shape
    routes.py    URL -> route template: a path segment is an id only with positive evidence (never by format); host /
                 service aliasing; ``operation_key`` -- THE operation id of a raw step (builder, plugin, controller)
    store.py     persistent store (atomic, inter-process lock), episode replay / merge
    query.py     where_am_i, how_to_reach (hyper-graph shortest path), which_operation, what_happens, replan, describe
    plugin.py    runtime plugin: online overlay, brief, the ``map`` tool, hints, utilization log
    agent.py     deterministic route-following policy (navigation benchmark)
    build.py / inspect.py / check.py   command-line tools
"""
from .adapters import AutoAdapter
from .model import Event, Learner, Session, SMap, confidence
from .query import QUERY_KINDS, MapQuery
from .routes import key_matches, operation_key, operation_matches
from .store import SMapStore, load_map, replay

__all__ = ["AutoAdapter", "Event", "Learner", "Session", "SMap", "confidence", "MapQuery", "QUERY_KINDS",
           "SMapStore", "load_map", "replay", "operation_key", "operation_matches", "key_matches"]

"""Discovery dependency graph (directive Part III section 20, Part IV G05; protocol section 7.3).

Nodes are VERIFIED discoveries (registry records). An edge parent -> child exists only with dependency EVIDENCE of
one of the kinds below whose test passed (the child's metric drops by the margin when the parent is removed) and
whose matched control (removing an unrelated mechanism) did not; chronological order is never evidence (an edge
offered with kind "chronology", "temporal", "co-occurrence" or without evidence is refused). Dependencies are never
supplied to a learner.

    g = DependencyGraph(); g.add_node(rec, domain="chemistry"); g.add_edge(pid, cid, evidence)
    g = DependencyGraph.from_registry(registry, domains)      # nodes + the edges in D4 records' evidence
    g.metrics(); g.depth_curve()                              # section 20 metrics; G05 series

Metrics: verified nodes; edges; dependency depth (longest chain, in nodes); branching factor (mean out-degree over
nodes with children, and over all nodes); cross-domain edges and cross-domain compositions (children whose parents
span >= 2 domains); functional reuse (nodes that are parents of >= 2 children; mean out-degree); new affordances
(verified D5 nodes); compositional discoveries (D4 nodes).
"""
from __future__ import annotations

EVIDENCE_KINDS = ("intervention", "ablation", "artifact_removal", "matched_comparison")
REFUSED_KINDS = ("chronology", "temporal", "co-occurrence", "correlation", "order")


class DependencyError(ValueError):
    pass


class DependencyGraph:
    def __init__(self):
        self.nodes: dict = {}
        self.edges: list = []

    def add_node(self, rec: dict, domain: str | None = None) -> None:
        if rec.get("verification_status") != "verified":
            raise DependencyError("only verified discoveries are nodes")
        vi = rec.get("verification_interval") or [None, None]
        self.nodes[rec["discovery_id"]] = {"level": rec["discovery_level"], "law_key": rec["mechanism_fingerprint"],
                                           "domain": domain or "unspecified", "learner_id": rec["learner_id"],
                                           "verified_by_transitions": vi[1] if isinstance(vi, (list, tuple)) else None}

    def add_edge(self, parent: str, child: str, evidence: dict) -> None:
        if parent not in self.nodes or child not in self.nodes:
            raise DependencyError("both ends of a dependency must be verified nodes")
        if parent == child:
            raise DependencyError("self-dependency")
        kind = (evidence or {}).get("kind")
        if kind in REFUSED_KINDS or kind not in EVIDENCE_KINDS:
            raise DependencyError(f"dependency evidence kind {kind!r} refused: edges need one of {EVIDENCE_KINDS} "
                                  "(never chronological order)")
        if evidence.get("status") != "PASS":
            raise DependencyError("the dependency test did not pass")
        if evidence.get("control_status") == "PASS":
            raise DependencyError("the matched control removal also lowered the child: not specific to the parent")
        if "control_status" not in evidence:
            raise DependencyError("a dependency needs a matched control (an unrelated mechanism removed)")
        if self._reaches(child, parent):
            raise DependencyError("edge would create a cycle")
        self.edges.append({"parent": parent, "child": child, "kind": kind,
                           "effect": evidence.get("effect"), "evidence_path": evidence.get("evidence_path")})

    def _reaches(self, a: str, b: str) -> bool:
        stack, seen = [a], set()
        while stack:
            x = stack.pop()
            if x == b:
                return True
            if x in seen:
                continue
            seen.add(x)
            stack.extend(e["child"] for e in self.edges if e["parent"] == x)
        return False

    @classmethod
    def from_registry(cls, registry, domains: dict | None = None) -> "DependencyGraph":
        g = cls()
        recs = registry.verified()
        for r in recs:
            g.add_node(r, (domains or {}).get(r["discovery_id"]))
        for r in recs:
            v = r["extension"].get("verification") or {}
            comp = v.get("composition") or (v.get("checks") or {}).get("composition") or {}
            if not isinstance(comp, dict):
                comp = {}
            for pid, pe in (comp.get("per_parent") or {}).items():
                if pe.get("pass"):
                    g.add_edge(pid, r["discovery_id"], {"kind": pe.get("evidence_kind", "ablation"), "status": "PASS",
                                                        "control_status": pe.get("control_ablation"),
                                                        "evidence_path": (r.get("evidence_paths") or [None])[0]})
        return g

    # ---------------------------------------------------------------------------------------------- metrics
    def children(self, n: str) -> list:
        return [e["child"] for e in self.edges if e["parent"] == n]

    def parents(self, n: str) -> list:
        return [e["parent"] for e in self.edges if e["child"] == n]

    def depth(self, nodes=None) -> int:
        nodes = set(self.nodes if nodes is None else nodes)
        memo = {}

        def d(n):
            if n not in memo:
                ps = [p for p in self.parents(n) if p in nodes]
                memo[n] = 1 + max((d(p) for p in ps), default=0)
            return memo[n]
        return max((d(n) for n in nodes), default=0)

    def metrics(self) -> dict:
        outdeg = {n: len(self.children(n)) for n in self.nodes}
        with_children = [v for v in outdeg.values() if v > 0]
        cross_edges = sum(1 for e in self.edges if self.nodes[e["parent"]]["domain"] != self.nodes[e["child"]]["domain"])
        cross_comp = sum(1 for n in self.nodes if len({self.nodes[p]["domain"] for p in self.parents(n)}) >= 2)
        return {"nodes": len(self.nodes), "edges": len(self.edges), "depth": self.depth(),
                "branching_factor_parents": (sum(with_children) / len(with_children)) if with_children else 0.0,
                "branching_factor_all": (sum(outdeg.values()) / len(outdeg)) if outdeg else 0.0,
                "cross_domain_edges": cross_edges, "cross_domain_compositions": cross_comp,
                "reused_nodes": sum(1 for v in outdeg.values() if v >= 2),
                "compositional_discoveries": sum(1 for n in self.nodes.values() if n["level"] == "D4"),
                "new_affordances": sum(1 for n in self.nodes.values() if n["level"] == "D5"),
                "edge_kinds": sorted({e["kind"] for e in self.edges})}

    def depth_curve(self) -> list:
        """G05: [(transitions, depth of the subgraph verified by then)] at each node's verification budget."""
        ts = sorted({v["verified_by_transitions"] for v in self.nodes.values()
                     if v["verified_by_transitions"] is not None})
        return [(t, self.depth([n for n, v in self.nodes.items() if v["verified_by_transitions"] is not None
                                and v["verified_by_transitions"] <= t])) for t in ts]

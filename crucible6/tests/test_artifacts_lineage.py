"""Dependency depth, reuse and lineage persistence (INTERFACE_CONTRACTS_v2 6.5, 6.6)."""
import numpy as np
import pytest

from crucible6.artifacts import LineageLog, dependency_edges, depth, reuse_events, reuse_summary
from crucible6.artifacts.lineage import track_store


def rec(tick, kind, aid, agents=None, absorbed=()):
    return {"tick": tick, "kind": kind, "id": aid, "agents": dict(agents or {}), "absorbed": list(absorbed),
            "parents": []}


def test_depth_counts_functional_dependency_chains_only():
    edges = [{"a": 1, "b": 2}, {"a": 2, "b": 3}, {"a": 1, "b": 4}, {"a": 5, "b": 6}]
    func = {(1, 2): True, (2, 3): True, (1, 4): False, (5, 6): False}
    d = depth(edges, func)
    assert d == {1: 2, 2: 1, 3: 0, 4: 0, 5: 0, 6: 0}
    assert depth(edges, {})[1] == 0


def test_dependency_edges_from_merge_records():
    recs = [rec(1, "create", 1), rec(2, "create", 2), rec(3, "merge", 1, {0: 1}, [2])]
    assert dependency_edges(recs) == [{"a": 1, "b": 2, "tick": 3, "agents": {0: 1}}]


def test_reuse_use_by_non_builder_and_incorporation_by_outsider():
    recs = [rec(1, "create", 1), rec(1, "modify", 1, {0: 3}),          # agent 0 builds 1
            rec(2, "create", 2), rec(2, "modify", 2, {1: 2}),          # agent 1 builds 2
            rec(3, "use", 1, {0: 1}),                                  # builder use: not reuse
            rec(4, "use", 1, {2: 2}),                                  # agent 2: reuse
            rec(5, "merge", 2, {1: 1}, [1]), rec(5, "modify", 2, {1: 1}),   # agent 1 incorporates 1: reuse
            rec(6, "use", 2, {0: 1})]                                  # agent 0 built part of 2: not reuse
    ev = reuse_events(recs)
    assert [(e["kind"], e["id"], e["agent"]) for e in ev] == [("use", 1, 2), ("incorporation", 1, 1)]
    s = reuse_summary(recs)
    assert s["artifacts_reused"] == 1 and s["per_artifact"][1] == {"use": 2, "incorporation": 1, "agents": [1, 2]}


def test_preexisting_artifacts_count_every_use_as_reuse():
    ev = reuse_events([{"tick": 0, "kind": "create", "id": 1, "agents": {}, "absorbed": [], "init": True},
                       rec(3, "use", 1, {0: 1})])
    assert len(ev) == 1 and ev[0]["builderless"]


def test_lineage_log_append_read_truncate_and_tracker_checkpoint(tmp_path):
    from crucible6.artifacts import ArtifactSpec, Tracker
    log = LineageLog(tmp_path / "run")
    recs = [rec(1, "create", 1), rec(2, "modify", 1, {0: 1}), rec(5, "use", 1, {1: 1})]
    log.append(recs)
    with open(log.records_path, "a") as f:
        f.write('{"tick": 9, "kind": "cre')                       # torn last line (crash)
    assert [r["tick"] for r in log.read()] == [1, 2, 5]
    log.truncate_after(2)
    assert [r["tick"] for r in log.read()] == [1, 2]
    sp = ArtifactSpec(H=4, W=5, A=1, K=1, NA=1, n_symbols=1, v2=True)
    B = np.zeros((4, 5, 2), np.int32)
    B[1, 1, 0] = 1
    st = {"tick": np.int64(3), "cell_bond": B, "cell_mark": np.zeros((4, 5), np.int32),
          "cell_matter": np.ones((4, 5, 1), np.int32), "cell_heat": np.zeros((4, 5), np.int32)}
    ts = Tracker(sp).init(st)
    sha = log.checkpoint(ts, state_sha="ab" * 32)
    back = log.load(sha)
    assert back.to_bytes() == ts.to_bytes() and log.index()[0]["tick"] == 3
    (log.blob_dir / f"{sha}.trk").write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        log.load(sha)


def test_track_store_replays_a_kernel_run(tmp_path):
    from crucible6.gen.handmade import tiny_config, tiny_params, tiny_state
    from crucible6.kernel import RunStore, run
    cfg = tiny_config(H=5, W=5, n_agents=1)
    params = tiny_params(cfg, [[1, 0], [0, 1], [1, 1]], mu=[10, 10, 30])
    state0 = tiny_state(cfg, agents=[{"pos": (2, 2), "dir": 0, "energy": 100}])
    store = RunStore(tmp_path / "s", durable=False)
    run(cfg, 0, lambda st: np.array([1], np.int32), 8, store, params=params, state0=state0)
    log = LineageLog(store.run_dir())
    ts, recs = track_store(store, log=log)
    assert ts.tick == 8 and recs == [] and ts.live_ids() == []       # v1 world: no artifacts exist

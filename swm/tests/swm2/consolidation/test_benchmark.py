"""Behavioural-utility benchmark (swm2.consolidation.bench): consolidation v2 vs the lexical L3 pass vs none, on one
deterministic synthetic stream with injected duplicates, drift, exceptions, scope-dependent facts and noise."""
import pytest

from swm2.consolidation.bench import run_benchmark


def _strip(res):
    out = {}
    for c in ("off", "l3", "v2"):
        if c in res:
            out[c] = {k: v for k, v in res[c].items() if k not in ("consolidation_wall_s",)}
    return out


@pytest.fixture(scope="module")
def long_run(tmp_path_factory):
    return run_benchmark(tmp_path_factory.mktemp("bench"), n_episodes=200, claims="derived")


def test_stream_is_long_and_has_every_injected_difficulty(long_run):
    assert long_run["config"]["episodes"] >= 200
    for c in ("off", "l3", "v2"):
        assert long_run[c]["entries_written"] == long_run["off"]["entries_written"] > 150  # same writes everywhere
        assert long_run[c]["final"]["queries"] == 75
    ops = {}
    for run in long_run["v2"]["runs"]:
        for k, n in run["ops"].items():
            ops[k] = ops.get(k, 0) + n
    assert ops.get("deduplicate", 0) > 0 and ops.get("new_version", 0) > 0 and ops.get("specialize", 0) > 0
    assert ops.get("quarantine", 0) > 0 and ops.get("promote", 0) > 0


def test_v2_serves_fewer_stale_entries_and_answers_more_correctly(long_run):
    off, l3, v2 = (long_run[c]["final"] for c in ("off", "l3", "v2"))
    assert v2["stale_rate"] < 0.5 * min(off["stale_rate"], l3["stale_rate"])
    assert v2["queries_served_stale"] < 0.5 * min(off["queries_served_stale"], l3["queries_served_stale"])
    assert v2["precision"] > max(off["precision"], l3["precision"]) + 0.1
    assert v2["first_hit_accuracy"] > max(off["first_hit_accuracy"], l3["first_hit_accuracy"]) + 0.05
    assert v2["recall_at_k"] >= min(off["recall_at_k"], l3["recall_at_k"]) - 0.05  # not bought with recall


def test_v2_keeps_what_was_answerable_and_confirms_only_what_is_right(long_run):
    v2 = long_run["v2"]
    assert v2["retention_of_answerable"] >= 0.95 and v2["retention_base"] >= 40
    assert all(r["lost"] == 0 or r["retention"] >= 0.9 for r in v2["runs"])
    assert v2["confirmed_entries"]["n"] >= 20 and v2["confirmed_entries"]["correct_everywhere_in_scope"] >= 0.9
    assert long_run["off"]["confirmed_entries"]["n"] == 0  # without consolidation nothing is ever settled
    assert v2["final"]["top_k_tokens_per_query"] <= 1.25 * long_run["off"]["final"]["top_k_tokens_per_query"]


def test_benchmark_is_deterministic(tmp_path):
    a = run_benchmark(tmp_path / "a", n_episodes=50, claims="explicit", conditions=("v2",))
    b = run_benchmark(tmp_path / "b", n_episodes=50, claims="explicit", conditions=("v2",))
    assert _strip(a) == _strip(b)

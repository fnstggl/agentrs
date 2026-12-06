"""Track D on the reference v3 transition: the prototype gaps (docs/research/M3_PROTOTYPES/asymmetry.py) reproduce
with the v3 channel intact vs ablated (receivers get silence, senders still choose and pay), with exact invariants
every tick. Shows the world rewards communication; never evidence that a learner discovers it."""
import numpy as np
import pytest

from crucible6.ref.trackd3 import run_episode

SEEDS = range(8)
# family -> minimum mean gap over SEEDS (measured on 8 seeds: +160, +52.5, +12.4; prototype: +184.6, +68.4, +14.3)
MIN_GAP = {"scout_forager": 100.0, "expert_novice": 25.0, "and_pair": 6.0}


@pytest.mark.parametrize("name", sorted(MIN_GAP))
def test_channel_gap_intact_vs_ablated(name):
    rows = {c: [run_episode(name, s, c) for s in SEEDS] for c in ("intact", "ablated")}
    mean = {c: sum(r["outcome"] for r in rows[c]) / len(SEEDS) for c in rows}
    assert mean["intact"] - mean["ablated"] >= MIN_GAP[name], mean
    assert all(r["invariant_failures"] == 0 for c in rows for r in rows[c])
    assert all(r["comm_energy"] > 0 for r in rows["ablated"])          # ablation removes delivery, not the cost


def test_evaluation_controls_act_on_perception_only():
    """evalx.comm.controls through the receiver-side filter: C1 equals the ablated condition exactly, C0 equals
    intact, and C2 (streams of other intact episodes) loses the scout/forager gap."""
    from crucible6.evalx.comm.controls import OnlineControl
    seeds = range(6)
    intact = [run_episode("scout_forager", s) for s in seeds]
    ablated = [run_episode("scout_forager", s, "ablated") for s in seeds]
    c0 = [run_episode("scout_forager", s, OnlineControl("C0"), episode=e) for e, s in enumerate(seeds)]
    c1 = [run_episode("scout_forager", s, OnlineControl("C1"), episode=e) for e, s in enumerate(seeds)]
    assert [r["outcome"] for r in c0] == [r["outcome"] for r in intact]
    assert [r["outcome"] for r in c1] == [r["outcome"] for r in ablated]
    assert [r["comm_energy"] for r in c1] == [r["comm_energy"] for r in ablated]
    streams = np.stack([r["sent"] for r in intact])                   # [E, T, A, B]
    c2 = [run_episode("scout_forager", s, OnlineControl("C2", c0_streams=streams, seed=7), episode=e)
          for e, s in enumerate(seeds)]
    mean = lambda rows: sum(r["outcome"] for r in rows) / len(rows)  # noqa: E731
    assert mean(intact) - mean(c2) >= 100 and all(r["invariant_failures"] == 0 for r in c2)

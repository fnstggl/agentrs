"""MASTER_DIRECTIVE 25: twenty deliberate defects. For 1-8, 15 and 16 a broken system stands next to a working one here; the others are proved in the tests named in WHERE."""
import copy
import os
import re

import numpy as np
import pytest
import torch

from swm2.investigation import builder as U
from swm2.investigation import decide as D
from swm2.investigation import exam as X
from swm2.investigation import gates as G
from swm2.investigation import investigator as I
from swm2.investigation import meta as M

WHERE = {1: "test_a_system_that_ignores_its_rows", 2: "test_a_system_with_random_weights", 3: "test_passes_that_do_nothing", 4: "test_identical_hypotheses", 5: "test_a_selector_that_is_the_fixed_policy", 6: "test_a_planner_that_ignores_its_horizon",
         7: "test_a_child_that_needs_its_parent", 8: "test_identical_children", 9: "test_memory_claims_reject_other_problems_missing_arms_and_memories_that_do_nothing", 10: "test_unchanged_parent_in_place_of_the_artifact", 11: "test_lineage_refuses_what_is_not_autonomous_or_not_shown",
         12: "test_changing_raw_judging_rows_changes_only_the_score", 13: "test_continue_from_the_chosen_row", 14: "test_splitting_a_run_changes_nothing_and_resetting_does", 15: "test_costs_without_rejected_candidates", 16: "test_costs_without_fallback_training",
         17: "test_memory_claims_reject_other_problems_missing_arms_and_memories_that_do_nothing", 18: "test_a_changed_policy_or_runner_closes_the_final_examination", 19: "test_researcher_seeds_must_have_targets_of_their_own_and_all_opponents", 20: "test_lineage_refuses_what_is_not_autonomous_or_not_shown"}


def test_every_defect_has_a_test():
    d = os.path.dirname(__file__)
    names = set(re.findall(r"^def (test_\w+)", "\n".join(open(os.path.join(d, f)).read() for f in os.listdir(d) if f.endswith(".py")), re.M))
    assert set(WHERE) == set(range(1, 21)) and not set(WHERE.values()) - names


@pytest.fixture(scope="module")
def ex():
    return X.Exam("mech", 48, salt=990)


@pytest.fixture(scope="module")
def net():
    """The trained investigator where it exists; a gate that only refuses would prove nothing."""
    if not os.path.exists(os.path.join(M.ART, "main.gated.0.pt")):
        pytest.skip("no trained investigator here (the checkpoint is not in the public repository)")
    return M.load("main.gated.0")


def test_a_system_that_ignores_its_rows(net, ex):
    assert G.observations(net, ex)["ok"]
    b = copy.deepcopy(net)
    b.blind = True
    assert not G.observations(b, ex)["ok"]


def test_a_system_with_random_weights(net, ex):
    assert G.parameters(net, ex)["ok"]
    b, g = copy.deepcopy(net), torch.Generator().manual_seed(5)
    with torch.no_grad():
        for p in b.parameters():
            p.copy_(p.flatten()[torch.randperm(p.numel(), generator=g)].reshape(p.shape))
    assert not G.parameters(b, ex)["ok"]


def test_passes_that_do_nothing(net, ex):
    class Same(I.Investigator):
        def think(self, ep, depth=None, **kw):
            return super().think(ep, 1, **kw)
    b = Same(**net.cfg)
    b.load_state_dict(net.state_dict())
    r = G.passes(b.eval(), ex)
    assert not r["ok"] and r["moved"] == 0
    assert G.passes(net, ex)["moved"] > 1e-3


def test_identical_hypotheses(net, ex):
    b = copy.deepcopy(net)
    f = b.decode

    def same(z):
        z = z.clone()
        z[:, -b.K:] = z[:, -b.K:-b.K + 1]
        return f(z)
    b.decode = same
    assert not G.hypotheses(b, ex)["ok"] and G.hypotheses(b, ex)["distance"] == 0


def test_a_child_that_needs_its_parent(net, ex):
    assert G.severed(net, ex)["ok"]

    def bound(q, pub):                                                                       # looks like a specialist and asks the parent every time
        return lambda x: I.logp(q(pub)[0], x, pub, q.K).detach()
    assert not G.severed(net, ex, export=bound)["ok"]


def test_identical_children(net, ex):
    assert G.children(net, ex)["ok"]
    b = copy.deepcopy(net)
    f = b.decode
    b.decode = lambda z: f(z.mean(0, keepdim=True).expand_as(z))
    assert not G.children(b, ex)["ok"]


def test_a_selector_that_is_the_fixed_policy():
    S = [D.Twins(np.random.default_rng([3, i]), 32, True) for i in range(4)]
    peek = lambda e: (e.perm == 5).argmax(1)
    assert not G.selector(lambda e: peek(e).copy(), peek, S)["ok"]
    assert G.selector(lambda e: (e.perm == e.clue[:, None]).argmax(1), peek, S)["ok"]


def test_a_planner_that_ignores_its_horizon():
    load = lambda a: torch.load(os.path.join(M.ART, f"twins_{a}_0.pt"), weights_only=True)
    if not os.path.exists(os.path.join(M.ART, "twins_full_0.pt")):
        pytest.skip("no trained planner here")

    def make(a):
        n = D.Policy(**load(a)["cfg"])
        n.load_state_dict(load(a)["state"])
        return n.eval()
    assert G.horizon(make("full"))["ok"] and not G.horizon(make("myopic"))["ok"]


def _pairs(m):
    """Different single operations on m nodes, by counting: products with repetition; gate and ratio ordered; max and near unordered; step, abs and sin of one node."""
    return m * (m + 1) // 2 + 2 * m * (m - 1) + 2 * (m * (m - 1) // 2) + 3 * m


def test_costs_without_rejected_candidates():
    w, counted = U.World(("cost",), 3, 24), 0
    for _ in range(3):
        counted += sum(_pairs(int(m)) for m, s in zip(w.m, w.stopped) if not s)
        P, C = w.candidates()
        w.add(P, C, U.loo()(w, P, C))
    assert G.cost(w.cost["candidates"], counted)["ok"]
    accepted = int((w.m - U.D).sum())
    assert 0 < accepted < counted and not G.cost(accepted, counted)["ok"]


def test_costs_without_fallback_training():
    """An improver that tries, rejects and falls back to ordinary training has used both."""
    from swm2.investigation import nested as N
    r, e = N.Researcher(16), N.Researcher(16)
    new, _, rec = N.modify(e, r, ("fallback",), 32, 1, B=4)
    assert G.cost(rec["steps"], 32, fallback_steps=32, reported_steps=rec["steps"])["ok"]
    assert not G.cost(rec["steps"], 32, fallback_steps=32, reported_steps=rec["steps"] - N.CHUNK)["ok"]

"""A graph and how it learns are changed, inherited, exported and deployed together; whoever does not ask for it gets exactly what there was before."""
import json

import pytest
import torch

from swm2.v3gpu import graph as G, keyed as KE, lab as LAB, learn as LE, teach as T, worlds as W

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the card")
PLAN = LAB.Plan(updates=20, batch=64, final=40, purse=1e9)


def research(propose, rounds=2, B=4):
    key, w, env, _ = T.problems("coupled test", B, W.TRAIN, most=1024)
    first = G.randomly(KE.sub(key, 12), name="first")
    J = W.Judge(w, 256)
    art, trace, N = LAB.episode(propose, env, PLAN, key, first, 24, rounds=rounds, J=J)
    return art, N, lambda a: LAB.fresh(a, env, 1024, PLAN, key, J)


def test_the_ordinary_rule_written_as_steps_is_the_ordinary_rule():
    a, b = LAB.ruled(LAB.plain(3, "cuda")), LE.rule(3, "cuda", **LAB.RULE)
    assert set(a) == set(b) and all(torch.allclose(a[k], b[k], rtol=1e-6) for k in a)


def test_without_rule_changes_it_is_evolution():
    a, N, f = research(LAB.evolution())
    b, M, g = research(LAB.coupled(graph=1.0, rule=0.0))
    assert torch.equal(N.held, M.held) and [json.loads(x)["nodes"] for x in a.texts] == [json.loads(x)["nodes"] for x in b.texts]
    assert torch.equal(f(a).mix, g(b).mix) and all('"learn"' not in x for x in a.texts) and all(LAB.told_rule(x) == LAB.PLAIN for x in b.texts)


def test_a_child_differs_from_its_parent_by_what_was_changed():
    art, N, _ = research(LAB.coupled())
    genes = N.genes[N.at(torch.arange(N.N, device="cuda").expand(4, -1))]
    kid = torch.arange(12, N.N, device="cuda")
    was = genes.gather(1, N.parent[:, kid][..., None].expand(-1, -1, 6))
    d = (genes[:, kid] - was).abs().sum(2)
    assert int(d.max()) == 1 and 0.3 < float((d == 1).float().mean()) < 0.9 and bool((genes[:, :12] == torch.tensor(LAB.PLAIN, device="cuda")).all())
    for i, x in enumerate(art.texts):                                                        # the sentence says how the trained graph learned
        assert list(LAB.told_rule(x)) == genes[i // art.top, art.chosen[i // art.top, i % art.top]].tolist()


def test_rules_alone_keep_the_first_graphs():
    art, N, _ = research(LAB.coupled(graph=0.0, rule=1.0))
    have = [{G.canon(N.pick(torch.full((4, 1), j, device="cuda")).text(i)) for j in range(12)} for i in range(4)]
    assert all(G.canon(x) in have[i // art.top] for i, x in enumerate(art.texts))


def test_deployment_uses_the_rule_of_the_sentence():
    art, N, f = research(LAB.always((3, 1, 1, 1, 1, 1), LAB.evolution()))
    a = f(art).mix
    art.texts = [json.dumps({k: v for k, v in json.loads(x).items() if k != "learn"}) for x in art.texts]
    assert not torch.allclose(a, f(art).mix)
    with pytest.raises(ValueError):
        LAB.told_rule('{"learn": [9, 0, 0, 0, 0, 0]}')


def test_a_plan_with_another_rule_is_followed_from_the_first_trial_to_the_deployment():
    global PLAN
    old, rule = PLAN, (2, 0, 1, 1, 0, 1)
    a, N, f = research(LAB.always(rule, LAB.evolution()))
    PLAN = LAB.Plan(updates=20, batch=64, final=40, purse=1e9, learn=rule)
    try:
        b, M, g = research(LAB.evolution())
        c, K, _ = research(LAB.coupled())
    finally:
        PLAN = old
    assert torch.equal(N.held, M.held) and a.texts == b.texts and torch.equal(f(a).mix, g(b).mix)
    assert LAB.learning("2.0.1.1.0.1") == rule and bool((K.genes[: 4 * 12] == torch.tensor(rule, device="cuda")).all())

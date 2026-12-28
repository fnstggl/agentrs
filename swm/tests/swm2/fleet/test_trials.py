import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet"))
import trials as T  # noqa: E402

from swm2.fleet import engine as F  # noqa: E402


def test_the_protocol_takes_the_factor_whose_trial_went_better():
    tried = np.array([[[.5, .9, np.nan], [.6, .2, .7]]])
    final = np.array([[[1., 2., 3.], [10., 20., 30.]]])
    assert T.paired(tried, final, (0, 1)).tolist() == [[1., 20., 30.]]
    r = np.random.default_rng(0)
    need = r.integers(0, 2, (3, 500))                                                        # every problem needs one of two factors, and the trial tells which
    whole = np.stack([np.where(need == 0, .7, 1.), np.where(need == 1, .7, 1.), np.full((3, 500), .8)], 1)
    tried = whole + r.normal(0, .01, whole.shape)
    one, two = T.choose(tried, whole, whole)
    assert one[1] == 2 and two[1] == (0, 1) and abs(two[0] - .7) < 1e-9


NF, b = F.NF, 3


def world(monkeypatch, policy, n=6):
    """The engine's order of calls (engine.investigate, then the first stretch of the training) around a policy; the outcome of a trial depends on the network and on the step size."""
    level, need = torch.linspace(.5, 1.5, n), torch.tensor([0., 1., 2., 3., 4., 5.])
    log, start = [], level[:, None]

    def reading(now, start):
        f = torch.zeros(n, 2, NF + F.KEPT)
        f[..., 0], f[..., NF], f[..., NF + 3], f[..., NF + 4], f[..., 8] = .1, ((now - start) / start)[:, None], (now / 2)[:, None], 1, need[:, None]
        return f

    def advance(tr, c, P, *a, **k):
        log.append(c["lr"][:, 0])
        return (level * (1 - .05 * need * c["lr"][:, 0].clamp(0, 1)))[:, None],

    def investigate(who, tr, J, graph=False, seen=None, h=None):
        for _ in range(J):
            z, h = who(seen(reading(level, level)), h)
            now = F.advance(tr, {"lr": z[..., 0]}, start)[0][:, 0]
            _, h = who(seen(reading(now, level)), h)
        return h
    monkeypatch.setattr(F, "advance", advance)
    monkeypatch.setattr(F, "investigate", investigate)
    policy.early = False

    def drive(who, *a):
        z, h = who(reading(level, level), a[0])
        F.advance(None, {"lr": z[..., 0]}, start)
        return None, h, {"chosen": torch.arange(n) % 2}
    monkeypatch.setattr(F, "drive", drive)

    def research():
        F.drive(policy, F.investigate(policy, None, 2, False, None))
        return log[-3:]
    return research


def rule(x):
    return x[:, None, None].expand(-1, 2, 12)


def by_response(f, h=None):
    """Takes smaller steps where the last trial helped little."""
    return rule(.5 if h is None else .5 + h), -f[:, 0, NF] if h is not None or f[0, 0, NF] != 0 else torch.zeros(len(f))


def by_start(f, h=None):
    """Looks at the difficulty of the problem before anything was tried, and never at what a trial did."""
    h = f[:, 0, NF + 3] if h is None else h
    return rule(h), h


def test_only_the_response_is_foreign_and_a_policy_that_reads_the_start_does_not_change(monkeypatch):
    """R000029/F77."""
    seen = {}
    for name, policy in (("response", by_response), ("start", by_start)):
        def full(f, h=None, policy=policy):
            return policy(f, h) if name == "start" else (rule(torch.full((len(f),), .5) if h is None else .5 + h), -f[:, 0, NF])
        research = world(monkeypatch, full)
        usual = F.investigate, F.advance, F.drive
        with T.Lab(F, b) as own:
            a = research()
        with T.Lab(F, b, "same", own.kept) as same:
            assert all(torch.equal(x, y) for x, y in zip(a, research()))
        with T.Lab(F, b, "response", own.kept) as other:
            c = research()
        with T.Lab(F, b, "outcome") as swapped:
            d = research()
        assert all(T.exact(own, same, 1, 1).values()) and T.exact(own, other, 1, 1)["rules"] == (name == "start")
        assert (F.investigate, F.advance, F.drive) == usual and [len(x) for x in own.rates] == [3] and not np.any(T.follows([own.rates], [same.rates], b))
        seen[name] = [np.mean(T.follows([own.rates], [x.rates], b), 1).tolist() for x in (other, swapped)]
        assert np.shape(T.follows([own.rates], [other.rates], b)) == (2, 2)                  # two researchers
        assert torch.equal(a[0], c[0])                                                       # the first rule cannot know the response
        before, after = own.kept[0][0], own.kept[0][1]
        x = T.foreign(before, after, b, 1, NF)
        assert torch.equal(x[..., :6], after[..., :6]) and torch.allclose(x[1, :, NF], after[0, :, NF]) and torch.allclose(x[1, :, NF + 3], before[1, :, NF + 3] * (1 + after[0, :, NF]))
    assert min(seen["response"][0]) > .01 and seen["start"][0] == [0, 0] and max(seen["start"][1]) > .01


def test_frozen_probes_know_nothing_of_what_is_judged(monkeypatch):
    """R000030/F77: exchange the other problems or what came out for them; frozen probes stay bit by bit, the mean of the batch moves."""
    def policy(f, h=None):
        return rule(.3 + f[:, 0, NF + 3] * .2 if h is None else .5 + h), -f[:, 0, NF]
    research = world(monkeypatch, policy)
    with T.Lab(F, b) as own:
        a = research()
    probes = T.freeze(own, b)
    assert len(probes) == 1 and len(probes[0]) == 2 and torch.allclose(probes[0][0][0, 0, 0], a[0][:3].mean())
    with T.Lab(F, b, "frozen", probes=probes) as fro:
        c = research()
    with T.Lab(F, b, "mean") as mean:
        d = research()
    assert torch.allclose(d[0][:3], a[0][:3].mean().expand(3)) and torch.allclose(c[0], d[0])      # same problems: the first probes agree
    usual = F.advance

    def others(tr, c, P, *a, **k):                                                           # other outcomes for all networks but the first of each researcher
        out = usual(tr, c, P, *a, **k)[0].clone()
        out[[1, 2, 4, 5]] *= .5
        return out,
    monkeypatch.setattr(F, "advance", others)
    with T.Lab(F, b, "frozen", probes=probes) as fro2:
        c2 = research()
    with T.Lab(F, b, "mean") as mean2:
        d2 = research()
    assert all(torch.equal(x, y) for x, y in zip(fro.applied[0][::2], fro2.applied[0][::2])) and torch.equal(c[1], c2[1])
    assert float((d[1][0] - d2[1][0]).abs()) > .01                                           # the first network's second probe moved, though nothing of its own did
    x = T.sample(fro, np.ones((2, 3)), 2)[0]
    assert len(x["applied"]) == 2 and x["applied"][0] != x["written for the trials"][0] and len(x["moves of the trials and of the first stretch"]) == 3 and x["state kept"] == [0, 1]


ARMS = ("no trials", "trials", "trials left out", "wrong outcome", "wrong response", "batch mean", "frozen probes", "one factor", "given protocol")


def test_the_reviews_example_shows_nothing():
    """R000029/F77: .83, .81, wrong .82, but without its trials the same researcher reaches .80."""
    same = lambda **k: {a: np.full((32, 16), k.get(a.replace(" ", "_"), .82)) + np.random.default_rng(0).normal(0, 1e-6, (32, 16)) for a in ARMS}
    x = T.read({"home": same(no_trials=.83, trials=.81, trials_left_out=.80)}, {"home": [[.4] * 32] * 2})["home"]
    assert x["trying pays"]["reading"] == x["uses the outcome"]["reading"] == "YES" and x["trials help the same"]["reading"] == "NO" and x["learned to use trials"] == "NOT SHOWN"
    good = {"home": same(no_trials=.83, trials=.81, trials_left_out=.83)}
    assert T.read(good, {"home": [[.4] * 32] * 2})["home"]["learned to use trials"] == "SHOWN"
    assert T.read(good, {"home": [[.01] * 32, [.02] * 32]})["home"]["learned to use trials"] == "NOT SHOWN" == T.read(good)["home"]["learned to use trials"]


def test_reading_on_known_truth():
    r = np.random.default_rng(1)
    block = r.normal(.85, .02, 16)
    x = lambda s, n=32: block + s + r.normal(0, .004, (n, 1)) + r.normal(0, .004, (n, 16))
    L = {"changed": {"no trials": x(.03), "trials": x(0), "trials left out": x(.02), "wrong outcome": x(.02), "wrong response": x(.02), "batch mean": x(0), "frozen probes": x(0), "one factor": x(.03, 1), "given protocol": x(-.02, 1)},
         "home": {"no trials": x(.03), "trials": x(0), "trials left out": x(.02), "wrong outcome": x(.02), "wrong response": x(0), "batch mean": x(0), "frozen probes": x(0), "one factor": x(0, 1), "given protocol": x(0, 1)}}
    y = T.read(L, {"changed": [[.1] * 32] * 2, "home": [[.1] * 32] * 2})
    assert y["changed"]["learned to use trials"] == "SHOWN" and y["changed"]["better than the given protocol"]["reading"] == "NO" and y["changed"]["chooses its experiments"]["reading"] == "NO"
    assert y["home"]["learned to use trials"] == "NOT SHOWN" and y["home"]["uses the outcome"]["reading"] == "YES"


def test_every_network_gets_its_own_factor():
    import math
    usual = F.decode
    lay, z = F.net_layout(2, 8, "cpu", torch.float32), torch.randn(6, F.net_layout(2, 8, "cpu", torch.float32).n, 12)
    a = F.decode(z, lay, 32)["lr"]
    with T.each_its_factor(F, torch.tensor([1., .1, 3., 1., .1, 3.])):
        b = F.decode(z, lay, 32)["lr"]
    assert F.decode is usual and torch.allclose((b - a).reshape(6, -1)[:, 0], torch.tensor([1., .1, 3., 1., .1, 3.]).log(), atol=1e-5) and abs(float((b - a)[2].mean()) - math.log(3)) < 1e-5


def test_researchers_are_counted_and_not_batches():
    """R000031/F77: batches of 12, 12 and 8 researchers, only the last eight react, by 0.16: the mean is 0.04 and SHOWN is withheld although every other gate passes; any partition gives the same."""
    def rates(parts, by, settings=6, b=4):
        out, at = [], 0
        for n in parts:
            x = torch.tensor([by if s >= 24 else 0. for s in range(at, at + n)]).repeat_interleave(b)
            out.append([[torch.zeros(n * b), x, x * .5] for _ in range(settings)])
            at += n
        return out
    base = T.follows(rates((12, 12, 8), .16), rates((12, 12, 8), 0.), 4)
    assert abs(np.mean(base[0]) - .04) < 1e-6 and abs(np.mean(base[1]) - .02) < 1e-6 and [len(x) for x in base] == [32, 32]
    for parts in ((32,), (24, 8), (1,) * 32):
        assert np.allclose(T.follows(rates(parts, .16), rates(parts, 0.), 4), base)
    same = {a: np.full((32, 16), {"no trials": .83, "trials": .81, "trials left out": .83, "wrong response": .82}.get(a, .82)) + np.random.default_rng(0).normal(0, 1e-6, (32, 16)) for a in ARMS}
    assert T.read({"home": same}, {"home": base})["home"]["learned to use trials"] == "NOT SHOWN"
    assert T.read({"home": same}, {"home": T.follows(rates((12, 12, 8), .24), rates((12, 12, 8), 0.), 4)})["home"]["learned to use trials"] == "SHOWN"


def test_a_missing_action_is_no_faithful_replay(monkeypatch):
    research = world(monkeypatch, by_start)
    with T.Lab(F, b) as own:
        research()
    with T.Lab(F, b, "same", own.kept) as same:
        research()
    assert all(T.exact(own, same, 1, 1).values())
    for part in ("emitted", "applied", "rates", "moved"):
        last = getattr(same, part)[0].pop()
        assert not all(T.exact(own, same, 1, 1).values()), part
        getattr(same, part)[0].append(last)
    same.rates[0].clear(), own.rates[0].clear()
    assert not T.exact(own, same, 1, 1)["step sizes"]


def test_nothing_crosses_from_one_block_to_another():
    """R000031/F76, for both exchanges."""
    before, after = torch.rand(2 * 32, 2, NF + F.KEPT) + .5, torch.rand(2 * 32, 2, NF + F.KEPT) + .5
    for swap in (lambda x: T.shifted(32, 16)(x), lambda x: T.foreign(before, x, 32, 16, NF)):
        y = after.clone()
        y[torch.arange(64) % 16 == 5] += 1
        assert set(((swap(y) != swap(after)).any(-1).any(-1).nonzero().flatten() % 16).tolist()) == {5}
        assert not torch.equal(swap(after), after)
    with pytest.raises(ValueError):
        T.Lab(F, 16, every=16)

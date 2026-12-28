"""Judge of descendants and the test of the skipped child (R000039/F86)"""
import numpy as np
import pytest

from swm2.v3cpu import descendants as DE
from swm2.v3cpu.challenge import Refused


def rows(late=.05, restored=.05, seed=0, owners=5, work=100):
    r, out = np.random.default_rng(seed), []
    for t in range(16):
        base = r.normal(.7, .1)
        for o in range(owners):
            for a in DE.ARMS:
                g = dict(late=late, restored=late - restored).get(a, 0)
                out.append(dict(owner=o, target=t, source=t // 2, memory="empty", arm=a, loss=float(base - g + .02 * r.normal()), work=work, parent=f"p{o}", decider=f"{a}{o}"))
    return out


def test_judge():
    k = "late descendant is a better researcher"
    assert DE.judge(rows())["empty"][k] == "SUPPORTED"
    assert DE.judge(rows(late=0))["empty"][k] != "SUPPORTED"
    assert DE.judge(rows(restored=0))["empty"][k] != "SUPPORTED"                                # the gain stays when the late mechanism is taken out: it was not its doing
    assert DE.judge(rows(late=-.05))["empty"][k] == "UNSUPPORTED"
    for bad in (lambda R: R[:-1], lambda R: R + R[:1], lambda R: [dict(r, parent=r["arm"]) for r in R], lambda R: [dict(r, work=200 if r["arm"] == "late" else 100) for r in R], lambda R: [dict(r, work=1.5) for r in R],
                lambda R: [dict(r, decider="same") for r in R], lambda R: [r for r in R if r["owner"] == 0]):
        with pytest.raises(Refused):
            DE.judge(bad(rows()))


def researcher(leak):
    """Offers eight children a round, pays for two, goes on from the best it knows; with ``leak`` it also looks at the outcomes of the others, as when a recorded pool is shown whole"""
    def run(outcome):
        known, trace, at = {}, [], 0
        for t in range(4):
            kids = [at * 10 + t * 100 + i for i in range(8)]
            sees = dict(known)
            paid = kids[:2] if t % 2 == 0 else kids[-2:]
            trace.append({"offered": kids, "paid": paid, "input": sorted(sees.items())})
            for c in (kids if leak else paid):
                known[c] = outcome(c)
            at = min(known, key=known.get) % 10
        return trace + [{"deployed": min(known, key=known.get)}]
    return run


def test_the_skipped_child():
    y = lambda c: 1 + ((c * 7919) % 101) / 101
    assert DE.skipped(researcher(False), y)["passes"]
    bad = DE.skipped(researcher(True), y)
    assert not bad["passes"] and bad["outcomes read without payment"] and bad["first round that differs"] == 1


def test_targets_and_losses():
    mech = lambda r, i: (str(i % 3), {}, lambda r: (lambda w: lambda x: x[:, 0] @ w)(r.normal(size=4)))
    pub, priv = DE.targets(mech, b"k", 9)
    assert set(pub) == {"seed", "k", "y"} and pub["y"].shape == (9, 2048)
    lp = np.full((2, 256, 4), -30.0)
    for j, t in enumerate((3, 5)):
        lp[j, :, :pub["k"][t]] = -np.log(pub["k"][t])
    a = dict(digest=DE.digest(pub), logp=lp, target=np.array([3, 5]), owner=np.array([0, 1]), arm=np.array(["late", "early"]), memory=np.array(["empty"] * 2), work=np.array([5, 6]), parent=np.array(["p", "p"]), decider=np.array(["d", "e"]))
    R = DE.losses(pub, priv, a)
    assert [r["loss"] for r in R] == pytest.approx([np.log(pub["k"][3]), np.log(pub["k"][5])]) and R[0]["work"] == 5 and isinstance(R[0]["work"], int)
    with pytest.raises(Refused):
        DE.losses(pub, priv, {**a, "digest": "x"})

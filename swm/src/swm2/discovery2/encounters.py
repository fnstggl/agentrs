"""E18, second half: kinds of mechanisms that nobody had when the learner practised are met again and again.

``pack``      earlier encounters: worlds of a kind with twelve random experiments each, the learner's own observations
``confirm``   registration after the freeze of ``laws`` and ``recall`` (see ``RULE``)
"""
from __future__ import annotations

ROLES = 2000                                                                                 # kinds with more possible assignments of roles are not kept: the search tries every one


def pack(name, split, kinds, per, first):
    from . import newkinds, packs                                                            # noqa: F401  (registers the kinds)
    return packs.build(name, split, kinds, per, first=first)


def tune(tag, family, dataset, worlds, net="E4.kernel.s0", steps=300, lr=5e-4, seed=0):
    """Strongest simple rival: the practised learner goes on practising on the same earlier worlds of this one kind. It is told which worlds belong together and that the new world is of this kind; the memory has to find that out."""
    from . import kernel, newkinds, nets                                                     # noqa: F401  (register learner and kinds)
    return nets.fit(tag, dataset=dataset, init=net, families=[family], worlds=worlds, steps=steps, lr=lr, seed=seed, every=steps, valid="dev")

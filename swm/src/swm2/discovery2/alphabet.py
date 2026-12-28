"""Three alphabets of channel laws for the confirmation of E21, written after its freeze (FREEZE_E21.json). None of these thirty laws is in ``mixes.PARTS``; no learner ever saw them. Form as there: (inputs, numbers of a world, law(own state, first input, second input, numbers))."""
from __future__ import annotations

import numpy as np

from . import mixes as M

u, soft = M.u, M.soft
bump = lambda x, w: np.exp(-(x / w) ** 2)
clip = lambda x, a: np.clip(x, -a, a)

# mechanics and flow
c1 = {
    "dead zone": (1, lambda r: (u(r, 1.4, 2.8), u(r, .2, .4), u(r, .6, 1.2)), lambda s, a, b, p: p[0] * np.sign(a) * np.maximum(np.abs(a) - p[1], 0) - p[2] * s),
    "stop": (1, lambda r: (u(r, .8, 1.6), u(r, .5, .8), u(r, 6, 12)), lambda s, a, b, p: p[0] * a - p[2] * np.sign(s) * np.maximum(np.abs(s) - p[1], 0) - .15 * s),
    "siphon": (2, lambda r: (u(r, 1., 2.), u(r, .3, .7)), lambda s, a, b, p: p[0] * np.sign(a - s) * np.sqrt(np.abs(a - s) + .02) + p[1] * b),
    "lever": (2, lambda r: (u(r, 1., 2.), u(r, .5, 1.)), lambda s, a, b, p: p[0] * a * (1 + b) - p[1] * s),
    "stiff spring": (1, lambda r: (u(r, .5, 1.), u(r, 1.2, 2.4), u(r, .7, 1.4)), lambda s, a, b, p: p[2] * a - p[0] * s - p[1] * s ** 5),
    "weather vane": (1, lambda r: (u(r, 1.2, 2.4), u(r, .7, 1.1)), lambda s, a, b, p: p[0] * np.sin(2 * (a - s)) - p[1] * s),
    "one way": (2, lambda r: (u(r, 2., 4.), u(r, .4, .8), u(r, .4, .8)), lambda s, a, b, p: p[0] * np.maximum(a - s, 0) - p[1] * s - p[2] * np.maximum(b, 0)),
    "stall": (1, lambda r: (u(r, 2.5, 4.5), u(r, .3, .5), u(r, .6, 1.2)), lambda s, a, b, p: p[0] * a * bump(a, 2 * p[1]) - p[2] * s),
    "friction of speed": (1, lambda r: (u(r, .8, 1.6), u(r, .4, .9), u(r, .1, .2)), lambda s, a, b, p: p[0] * a - p[1] * np.tanh(s / p[2]) - .2 * s),
    "mill": (2, lambda r: (u(r, 1., 2.), u(r, .5, 1.1)), lambda s, a, b, p: p[0] * a * np.abs(a) + .6 * b - p[1] * s),
}

# life and chemistry
c2 = {
    "logistic": (1, lambda r: (u(r, 1.2, 2.4), u(r, .5, 1.)), lambda s, a, b, p: p[0] * (.8 * np.maximum(s + 1.1, 0) * (1 - np.maximum(s + 1.1, 0) / 2) - .25) + p[1] * a + 2 * np.maximum(-1.1 - s, 0)),
    "competition": (2, lambda r: (u(r, 1.4, 2.8), u(r, .3, .6), u(r, .6, 1.2)), lambda s, a, b, p: p[0] * a / (p[1] + np.abs(a) + 2 * np.abs(b)) - p[2] * s),
    "poison": (1, lambda r: (u(r, 2., 4.), u(r, .4, .8), u(r, .6, 1.2)), lambda s, a, b, p: p[0] * a / (p[1] + 3 * a * a) - p[2] * s),
    "cooperation": (2, lambda r: (u(r, 1.5, 3.), u(r, .3, .6), u(r, .6, 1.2)), lambda s, a, b, p: p[0] * (soft((a + b - p[1]) / .15) - .5) - p[2] * s),
    "decay by partner": (2, lambda r: (u(r, .9, 1.8), u(r, .4, .8), u(r, .8, 1.8)), lambda s, a, b, p: p[0] * a - s * (p[1] + p[2] * b * b)),
    "adsorption": (1, lambda r: (u(r, 1.2, 2.4), u(r, .4, .9)), lambda s, a, b, p: p[0] * (a + 1) * (1 - s) * .5 - p[1] * (s + 1)),
    "excitable": (1, lambda r: (u(r, 2., 4.), u(r, -.2, .2), u(r, .7, 1.3)), lambda s, a, b, p: -p[0] * (s + .9) * (s - p[1]) * (s - .9) + p[2] * a),
    "warmth": (2, lambda r: (u(r, .5, 1.), u(r, .8, 1.4), u(r, .5, 1.)), lambda s, a, b, p: p[0] * np.exp(p[1] * b) * a - p[2] * s),
    "saturated outflow": (1, lambda r: (u(r, .8, 1.6), u(r, .8, 1.6), u(r, .15, .4)), lambda s, a, b, p: p[0] * a - p[1] * s / (p[2] + np.abs(s)) - .1 * s),
    "dose window": (1, lambda r: (u(r, 1.2, 2.4), u(r, .2, .5), u(r, .6, 1.2)), lambda s, a, b, p: p[0] * (bump(a - p[1], .35) - .4) - p[2] * s),
}

# signals and decisions
c3 = {
    "staircase": (1, lambda r: (u(r, .8, 1.6), u(r, .8, 1.4)), lambda s, a, b, p: p[0] * (soft((a + .45) / .05) + soft((a - .45) / .05) - 1) - p[1] * s),
    "rectifier": (1, lambda r: (u(r, 1.5, 3.), u(r, .6, 1.2)), lambda s, a, b, p: p[0] * (np.abs(a) - .5) - p[1] * s),
    "comparator": (2, lambda r: (u(r, .9, 1.8), u(r, .6, 1.2)), lambda s, a, b, p: p[0] * np.tanh((a - b) / .1) - p[1] * s),
    "larger one": (2, lambda r: (u(r, 1., 2.), u(r, .6, 1.2)), lambda s, a, b, p: p[0] * np.maximum(a, b) - p[1] * s - .3),
    "selector": (2, lambda r: (u(r, 1., 2.), u(r, .4, .9), u(r, .6, 1.2)), lambda s, a, b, p: p[0] * np.where(b > 0, a, -p[1] * a) - p[2] * s),
    "loudness": (1, lambda r: (u(r, .8, 1.5), u(r, 4., 9.), u(r, .6, 1.2)), lambda s, a, b, p: p[0] * np.sign(a) * np.log1p(p[1] * np.abs(a)) / 1.5 - p[2] * s),
    "tuned": (2, lambda r: (u(r, 1.5, 3.), u(r, .25, .45), u(r, .6, 1.2)), lambda s, a, b, p: p[0] * a * bump(b, p[1]) - p[2] * s),
    "fold": (1, lambda r: (u(r, 1., 2.), u(r, 1.8, 2.6), u(r, .6, 1.2)), lambda s, a, b, p: p[0] * np.cos(p[1] * a) - p[2] * s - .2),
    "quick when far": (1, lambda r: (u(r, .3, .7), u(r, .6, 1.4)), lambda s, a, b, p: (a - s) * (p[0] + p[1] * (a - s) ** 2)),
    "damper": (2, lambda r: (u(r, 1., 2.), u(r, .5, 1.), u(r, .8, 1.6)), lambda s, a, b, p: p[0] * a / (1 + 4 * b * b) - p[1] * s - .3 * p[2] * s ** 3),
}

NAMES = ("c1", "c2", "c3")
for q_, p_ in zip(NAMES, (c1, c2, c3)):
    M.register(q_, q_, 110, parts=p_, tag=(q_,))
    M.register(q_ + "big", q_ + "big", 5, parts=p_, n=5, tag=(q_, "five channels"))

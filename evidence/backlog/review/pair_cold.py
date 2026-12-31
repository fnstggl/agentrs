"""Blind direct fit for the fixed Repeat schedule (16 or 32 paid orders)."""
import math
import operator


def _site(order):
    return 0 if order < 2 else 1 + (order-2) % 13


def _check(x, y):
    if len(x) != len(y) or len(x) not in (16, 32):
        raise ValueError('Repeat requires 16 or 32 orders')
    try:
        data = []
        for j, (w, answers) in enumerate(zip(x, y)):
            expected = 0 if j == 1 else 2*_site(j) + 1
            if (len(w) != 12 or len(answers) != 12 or
                any(type(v) is bool or operator.index(v) != expected for v in w) or
                any(type(v) is bool or operator.index(v) not in (-1, 1) for v in answers)):
                raise ValueError('not a valid Repeat transcript')
            data.append([operator.index(v) for v in answers])
    except TypeError as e:
        raise ValueError('integer tokens and responses required') from e
    return data


def _profile(y, undo):
    gains = [0]
    total, ticks = 1., 0
    for i in range(1, 14):
        possible = [-2, 2] if i == 1 else [-2, -1, 1, 2]
        weight = []
        for g in possible:
            value = 1.
            for j in range(i+1, len(y), 13):
                a = b = c = 0
                for reply in y[j]:
                    value *= (10 + reply*(2*a+b+c))/10.
                    ticks += 1
                    if reply == 1:
                        a, b, c = g, a, b
                    elif undo:
                        a, b, c = b, c, 0
            weight.append(value)
        normalizer = 0.
        for w in weight:
            normalizer += w
        total *= normalizer/len(possible)
        cumulative = 0.
        for v, w in zip(possible, weight):
            cumulative += w/normalizer
            if cumulative >= .5:
                gains.append(v)
                break
    return total, gains, ticks


def solve(x, y):
    """Return one legal queue or key and a receipt. Caller refits the display sign."""
    y = _check(x, y)
    fixed = [1., 1.] + [1/26]*26
    for j, answers in enumerate(y):
        d = -1 if j == 1 else 1
        s = d*sum(answers)
        hi = math.ldexp(3.**((12+s)//2), -12)
        lo = math.ldexp(3.**((12-s)//2), -12)
        for k in range(14):
            change = k and _site(j) == k
            fixed[2*k] *= lo if change else hi
            fixed[2*k+1] *= hi if change else lo
    hold, h, th = _profile(y, False)
    undo, u, tu = _profile(y, True)
    stripe = 0.
    for w in fixed[2:]:
        stripe += w
    scores = [fixed[0], fixed[1], stripe, hold, undo]
    if max(scores[:3]) > max(hold, undo):
        key = max(range(28), key=fixed.__getitem__)//2
        spec = [key, [], [], []]
    elif undo > hold:
        spec = [-1, u, [[3, 4, 0], [1, 2, 3]], [2, 1, 1]]
    else:
        spec = [-1, h, [[2, 3, 4], [1, 2, 3]], [2, 1, 1]]
    work = dict(orders=len(y), observations=12*len(y), fixed_products=28*len(y),
                dynamic_ticks=th+tu, profiles=2, gain_likelihoods=100, signed_controls=28)
    return spec, dict(work=work, mass={k: v/sum(scores) for k, v in
                     zip(('Keep', 'Flip', 'Stripe', 'Hold', 'Undo'), scores)})

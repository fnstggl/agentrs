"""Evaluator only. Annotation overlay rules expressed as ordinary set operations."""
from random import Random

KINDS = ('keep', 'relabel', 'binding', 'state', 'exception', 'joint', 'composition',
         'nested', 'outside')
# 0 idle, 1 enter local scope, 2 restore. Edit codes 3..14 toggle a named
# mark on a named item. Final event 15 or 16 requests an ordered reference.


def render(case, word):
    pages = [set(), set()]
    stack = []
    for token in word[:-1]:
        if token == 1:
            if len(stack) == 2:
                raise ValueError('depth')
            stack.append([s.copy() for s in pages])
        elif token == 2:
            if not stack:
                raise ValueError('restore')
            pages = stack.pop()
        elif 3 <= token <= 14:
            page, mark = divmod((token - 3)//2, 3)
            if token % 2:
                pages[page].add(mark)
            else:
                pages[page].discard(mark)
        elif token != 0:
            raise ValueError('unknown token')
    if word[-1] not in (15,16):
        raise ValueError('reference')
    subject = word[-1]-15
    if 2 <= case < 16 and case % 2:
        subject = 1-subject
    a, b = pages[subject], pages[1-subject]
    if case == 0:
        return int(0 in a)
    if case == 1:
        return int(0 not in a)
    if case < 4:
        return int(1 in a)
    if case < 6:
        return int(2 in a)
    if case < 8:
        return int(0 in a and 1 not in b)
    if case < 10:
        return int(0 in a and 1 in b)
    if case < 12:
        return int((0 in a or 2 in b) and 1 not in a)
    if case < 14:
        return int((0 in a and 2 not in b) != (1 in a or 0 in b))
    if case < 16:
        return int(1 in a if 0 in a else 2 in b)
    # Two identical paid channels. A subsequent expiry event after tick
    # ten is observable only by changing the maximum allowed horizon.
    return int(0 in a) ^ int(case == 17 and len(word) > 10)


def buy(case, word):
    if len(word) != 10 or any(type(x) is not int for x in word):
        raise ValueError('illegal length or token')
    return render(case, word)


def examples(case, swap):
    rows = []
    for bits in range(8):
        actions = [3 + 6*i + 2*k for i in (swap, 1-swap) for k in range(3) if bits >> k & 1]
        word = tuple(actions + [0]*(9-len(actions)) + [15+swap])
        rows.append((word, buy(case, word)))
    return rows


def fresh(context, seed, swap):
    """Longer nested histories with decoy changes, cancellations and a role reversal."""
    r = Random(410003*seed+context)
    edits = [3+2*(j%3+3*((j//3)^swap)) for j in range(6) if context >> j & 1]
    r.shuffle(edits)
    # Restore the inner edits wholesale. The final reference is in outer scope.
    noise = r.choices(range(3,15), k=5)
    return tuple([1,3,4] + edits + [1] + noise + [2,15+swap])


def references():
    """Hand-built ceilings, never used by synthesis. Independent VM check."""
    out = [0, 0]
    for kind in range(1,8):
        for a,b,c,s,t,u in ((0,1,2,3,4,5), (3,4,5,0,1,2)):
            out.append([b,c,('-',a,t),('&',a,t),('-',('|',a,u),b),
                        ('^',('-',a,u),('|',b,s)),('|',('&',a,b),('-',u,a))][kind-1])
    return out

"""A transaction terminal for independent out-of-family development.

Three buttons route among three visible modes. The old idle input arms a
transaction in the new terminal. A button then proposes its ordinary action.
The action commits only if the next button acknowledges that request according
to an unknown permutation. A mismatched response cancels. Idle while armed
or pending cancels. Until commitment the display remains at the initial mode.

All three possible requests change the originating mode on success, and each
mode can directly reach both alternatives. The commissioning sample covers
every ordinary transition, without any transaction. No demonstrations of
successful requests are supplied.
"""
from random import Random


def device(seed):
    if type(seed) is not int:
        raise ValueError('integer seed required')
    key='transaction-terminal/1/'+str(seed)
    wiring=Random(key+'/wiring')
    visible=Random(key+'/display').sample(range(4),3)
    buttons=Random(key+'/buttons').sample(range(4),4)
    idle=buttons[-1]
    ack=Random(key+'/reply').sample(buttons[:3],3)
    old=[]
    for caller in range(3):
        destinations=[i for i in range(3) if i!=caller]
        destinations.append(wiring.choice(destinations))
        wiring.shuffle(destinations)
        row=[caller]*4
        for button,destination in zip(buttons[:3],destinations,strict=True):
            row[button]=destination
        old.append(row)
    current=[row.copy() for row in old]
    labels=visible.copy()
    for caller in range(3):
        first=len(current)
        current[caller][idle]=first
        armed=[caller]*4
        current.append(armed)
        for button,confirm in zip(buttons[:3],ack,strict=True):
            armed[button]=len(current)
            pending=[caller]*4
            pending[confirm]=old[caller][button]
            current.append(pending)
        labels.extend([visible[caller]]*4)
    order=[0]+Random(key+'/private-ids').sample(range(1,len(current)),len(current)-1)
    ids={state:i for i,state in enumerate(order)}
    hidden=dict(graph=[[ids[x] for x in current[s]] for s in order],
                labels=[labels[s] for s in order])
    # Greedy cover of public edges only. The acknowledgment map, target
    # topology and replies never affect which words the host supplies.
    r=Random(key+'/setup')
    words=[]
    unseen={(s,b) for s in range(3) for b in buttons[:3]}
    while len(words)<8:
        w=[]
        if unseen:
            s,b=r.choice(sorted(unseen))
            if s:
                w.append(r.choice([x for x in buttons[:3] if old[0][x]==s]))
            w.append(b)
        w.extend(r.choices(buttons[:3],k=6-len(w)))
        if tuple(w) in words:
            continue
        state=0
        for a in w:
            unseen.discard((state,a))
            state=old[state][a]
        words.append(tuple(w))
    if unseen:
        # Any first six-command path covers at least two different edges.
        # Each subsequent path must cover one more of the original nine.
        raise RuntimeError('setup coverage failed')
    return dict(graph=old,labels=visible),hidden,words

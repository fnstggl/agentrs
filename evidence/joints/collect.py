"""One public API call per observation. No judge inputs are passed to a buyer."""
import sys
from . import host, interface
from .records import (BUYERS, archive, canonical, digest, eligible, measure,
                      require, setup, receipt, path, read)


def init(b):
    if b=='challenge':
        from . import challenge
        detail = challenge.setup()
        return challenge, detail
    from .infer import Grid
    model = Grid()
    return model,model.stats()


def rollout(choose,ask,n=32):
    x,y,events = [],[],[]
    for _ in range(n):
        word,event = choose([w.copy() for w in x],y.copy())
        interface.validate(word)
        require(0<=event['p']<=1, 'forecast')
        # Commit prior to opening the sensor even for forced calibrations.
        events.append(dict(event,prefix=digest(canonical([x,y,word,event]))))
        x.append(word.copy())
        y.append(ask(word))
    interface.history(x,y,n)
    return dict(x=x,y=y,events=events)


def run(g,k,b,model,replay=None):
    def policy(ask):
        if b=='challenge':
            choose = model.Buyer().choose
        else:
            choose = lambda x,y:model.choose(x,y,b)
        return rollout(choose,ask)

    ledger = []
    if replay is None:
        sensor = host.sensor(g,k)
    def ask(w):
        if replay is None:
            v = sensor(w)
        else:
            i = len(ledger)
            require(w==replay['x'][i],'replay order')
            v = replay['y'][i]
        ledger.append((w.copy(),v))
        return v
    data,cost = measure(policy,ask)
    x,y = data['x'],data['y']
    require(ledger==list(zip(x,y)),'complete tape')
    if replay is not None:
        require(canonical(data)==canonical(replay),'replay forecasts')
    bill = {str(n):interface.costs(x[:n]) for n in (1,2,4,8,16,32)}
    return dict(g=g,k=k,sha=digest(canonical([x,y])),data=data,cost=cost,
                bill=bill,within=eligible(cost) and bill['32']['actions']<=256)


def main(b,stop=0):
    require(b in BUYERS,'buyer')
    tag = 'tapes-'+b
    if path(tag).exists():
        read(tag)
        return
    model = setup(tag,lambda:init(b))
    archive(tag,lambda g,k:run(g,k,b,model),stop)
    if path(tag).exists():
        receipt(tag)


if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 0)

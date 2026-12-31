"""Generate all choices through the noisy host port, without assessment."""
from hashlib import sha256
import json
from pathlib import Path
from runoff import host
if __package__:
    from . import flood
else:
    import flood

DIGEST='0ce9db25ec5987940538613c0c5a0854b6aebf04f276817e35c2e90b200432a6'


def canonical(value):
    return json.dumps(value,separators=(',',':'),sort_keys=True,allow_nan=False)


def buy(key,kind):
    port=host.port(host.source(key,kind),key)
    log=[]
    def ask(word):
        value=port(word)
        log.append([word[:],value])
        return value
    record=flood.run(ask)
    x=record['x']
    if len(log)!=32 or [p for p,y in log]!=x or [y for p,y in log]!=record['y'] or x[:2]!=[[4],[22]]:
        raise ValueError('transcript')
    locks={}
    charges={}
    for size in ('16','32'):
        tape=[log[:int(size)],record['choices'][size]]
        locks[size]=sha256(canonical(tape).encode()).hexdigest()
        charges[size]=host.charges(x[:int(size)])
    return dict(key=key,kind=kind,locks=locks,charges=charges,record=record)


def all_cases():
    if sha256(Path(flood.__file__).read_bytes()).hexdigest()!=DIGEST:
        raise ValueError('unregistered solver')
    return [buy(g,k) for g in range(82100,82108) for k in ('Keep','Flip','Local','Direct','Transit')]


if __name__=='__main__':
    print(canonical(all_cases()))

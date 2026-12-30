"""Evaluator only. A reset word opens fresh resources and yields ONE bit."""
from functools import lru_cache
import sqlite3
from random import Random

KINDS = ('alias','evict','keep','relabel')

def setup(seed, kind):
    r=Random(987243+seed)
    ports=list(range(8))
    r.shuffle(ports)
    groups=r.choice([2,3,4,5])
    ids=list(range(groups))+[r.randrange(groups) for _ in range(8-groups)]
    layout=tuple(ids[i] for i in ports)
    if kind in ('keep','relabel'):
        layout=tuple(range(8))
    return layout, kind=='alias', int(kind=='relabel')

def trial(word,layout,alias,invert,engine='sql',width=3):
    if not 1<=len(word)<=64 or any(type(x)!=int or not 0<=x<512 for x in word):
        raise ValueError('word')
    stores={}
    calls=[]
    def make():
        @lru_cache(maxsize=width)
        def execute(key):
            calls.append(1)
            return key
        return execute
    try:
        for x in word:
            chan,obj=divmod(x,64)
            slot=layout[chan]
            key=obj if alias else x
            if slot not in stores:
                if engine=='sql':
                    db=sqlite3.connect(':memory:',cached_statements=width)
                    db.set_authorizer(lambda *args: calls.append(1) or sqlite3.SQLITE_OK)
                    stores[slot]=db
                elif engine=='memo':
                    stores[slot]=make()
                else:
                    raise ValueError('engine')
            calls.clear()
            if engine=='sql':
                if stores[slot].execute('SELECT '+str(key)).fetchone()!=(key,):
                    raise ValueError('wrong response')
            else:
                stores[slot](key)
        return int(not calls)^invert
    finally:
        if engine=='sql':
            for db in stores.values():
                db.close()

def goals(seed,n=128):
    # New identifiers, variable length and unrelated traffic. Repeat a
    # prior request with either the same client or another client.
    r=Random(13233+seed)
    result=[]
    for _ in range(n):
        ports=r.sample(range(8),r.randint(2,8))
        objects=r.sample(range(8,64),r.randint(3,10))
        w=[64*r.choice(ports)+r.choice(objects) for j in range(r.randint(3,19))]
        x=r.choice(w)
        w.append(x if r.random()<.5 else 64*r.choice(ports)+x%64)
        result.append(tuple(w))
    return result

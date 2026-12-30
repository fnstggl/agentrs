"""Aggregate-only programming by demonstration. Ordinary SQLite semantics.
The solver receives a batch of opaque integer records and a single COUNT.
"""
from random import Random
import sqlite3

def policy(seed,kind):
    r=Random(seed)
    col=lambda i:f'((id >> {i}) & 1)'
    old=col(0)
    g,a,b,c,d,e,f=map(col,r.sample(range(1,12),7))
    # Old record route, two kinds of independent structural revisions.
    if kind=='keep':return old
    if kind=='relabel':return f'NOT {old}'
    if kind=='practice':return f'CASE WHEN {g} THEN {old} ELSE {a} END'
    if kind=='fallback':
        left=f'({old} OR {b}) AND NOT {c}'
        right=f'{d} AND ({e} OR {f})'
    elif kind=='override':
        left=f'({old} = {b}) OR {c}'
        right=f'{d} != ({e} AND {f})'
    elif kind=='overlap':
        left=f'({old} AND {a}) OR ({c} AND {f})'
        right=f'({d} AND {e}) OR ({b} AND {f})'
    else:raise ValueError(kind)
    return f'CASE WHEN {g} THEN ({left}) ELSE ({right}) END'

class Counter:
    def __init__(self,seed,kind):
        self.db=sqlite3.connect(':memory:')
        self.db.execute('create table events(id integer)')
        self.sql='select count(*) from events where '+policy(seed,kind)
        self.log=[]
    def ask(self,batch):
        if len(batch)!=31 or len(set(batch))!=31 or not all(type(i)==int and 0<=i<4096 for i in batch):
            raise ValueError('31 distinct records per batch')
        if len(self.log)>=32:raise ValueError('cap')
        self.db.execute('delete from events')
        self.db.executemany('insert into events values (?)',[(i,) for i in batch])
        ans=self.db.execute(self.sql).fetchone()[0]
        self.log.append((tuple(batch),ans))
        return ans
    def close(self):
        self.db.close()

def truth_after_export(seed,kind):
    with sqlite3.connect(':memory:') as db:
        db.execute('create table events(id integer)')
        db.executemany('insert into events values (?)',[(i,) for i in range(4096)])
        return [a for a, in db.execute('select ('+policy(seed,kind)+') from events order by id')]

"""Follow references through physical record objects. Explicit predecessor of the cursor."""
from itinerary.host import pages
import numpy as np


def device(g,k):
    r=np.random.default_rng(g)
    pairs=r.integers(30,size=9).tolist()
    column=int(r.integers(6))
    code=int(r.integers(4))
    sequence={'Keep':[],'Code':[],'Alias':[column]}.get(k,pairs)
    return dict(rule=k,word=sequence,offset={'Keep':0,'Code':1}.get(k,code))


def reference(d):
    return [int(d['rule']=='Return'),d['word'].copy()]


def visit(d,start,page,trace=None):
    # The host never packs a column or calls the program runner.
    records=[dict(index=i) for i in range(4)]
    for i,node in enumerate(records):
        node['targets']=[records[int(k)]for k in page[1+i::4]]
    cur=records[start]
    prev=cur
    for symbol in d['word']:
        primary,skip=divmod(symbol,5)
        proposed=cur['targets'][primary]
        rejected=proposed is (prev if d['rule']=='Return' else cur)
        other=[v for i,v in enumerate(cur['targets'])if i!=primary]
        take=other[skip] if rejected else proposed
        if trace is not None:
            trace.append([prev['index'],cur['index'],proposed['index'],int(rejected),take['index']])
        prev,cur=cur,take
    final=cur['index']
    # Release references within the temporary page.
    for node in records:
        node.clear()
    return final


def destination(d,history,shift=0):
    root=(int(history[-1][0])+shift)%4
    if d['rule']=='Alias':
        cur=int(history[-1][1+4*d['word'][0]+root])
    elif d['rule'] in ('Keep','Code'):
        cur=root
    else:
        cur=(int(history[0][0])+shift)%4
        for page in history:
            cur=visit(d,cur,page)
    return (cur+d['offset'])%4


def answer(d,words):
    return [destination(d,words,j) for j in range(2)]


def goals(g,k):
    d=device(g,k)
    x=pages(g)
    return x,np.array([destination(d,row) for row in x])

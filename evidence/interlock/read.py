"""G2-v2 binary endpoint adapter. A statistical success still needs external review.

The precommitted manifest and raw bundle hashes come from the independent
disposition, never from the submitted scores. Source-specific readers must
attest the ledger, paid traces, group independence, bytes and mechanism tests.
"""
import json
import re
import sys
from pathlib import Path
from work.route import digest, canonical, require
from .gate import ARMS, STRUCTURE, evaluate, interval, contrasts

STRATA=STRUCTURE+('keep','relabel')
TRANSFER={'intact','restore','wrong','empty','deleted','misleading'}


def sha(s):
    return isinstance(s,str) and re.fullmatch('[0-9a-f]{64}',s) is not None


def accuracy(row,expected,count):
    require(set(row)=={'gold','output','hash','work'},'raw response fields')
    for key in ('output','hash','work'):
        require(set(row[key])==expected,'control set')
    require(all(sha(x) for x in row['hash'].values()),'artifact')
    require(all(type(x) is int and x>0 for x in row['work'].values()),'work')
    require(all(type(x) is int and 0<=x<1<<count for x in
                (row['gold'],*row['output'].values())),'packed responses')
    for field in ('output','hash'):
        z=row[field]
        if 'live' in expected:
            require(z['live']==z['identity']==z['restore'],'integrity')
        else:
            require(z['intact']==z['restore'],'restoration')
    return {k:1-(bits^row['gold']).bit_count()/count for k,bits in row['output'].items()}


def decode(unit,m):
    require(set(unit)=={'id','history','generator','traces','strata'}
            and set(unit['strata'])==set(STRATA),'unit fields')
    require(all(sha(unit[x]) for x in ('history','generator','traces')),'unit provenance')
    b=dict(id=unit['id'],history=unit['history'],work=dict.fromkeys(ARMS,0),reuse={})
    safe={}
    for k in STRATA:
        d=unit['strata'][k]
        require(set(d)=={'16','32','reuse'},'budgets')
        b[k]={}
        for n in ('16','32'):
            fields=set(ARMS)-({'rebuild'} if n=='16' else set())
            b[k][n]=accuracy(d[n],fields,m['goals'])
            for a,x in d[n]['work'].items():
                b['work'][a]=max(x,b['work'][a])
        require(d['16']['gold']==d['32']['gold'] and
            all(h==d['32']['hash'][a] for a,h in d['16']['hash'].items()),'freeze')
        transfer=d['reuse']
        require(set(transfer)=={'delivered','donor_rows','purchases'} and
                type(transfer['donor_rows']) is int and transfer['donor_rows']==0 and
                transfer['purchases']==8,'transfer boundary')
        q=accuracy(transfer['delivered'],TRANSFER,m['goals'])
        require(max(transfer['delivered']['work'].values())<=m['cap'],'transfer cost')
        if k in STRUCTURE:
            b['reuse'][k]=dict(q,donor_rows=0)
        else:
            safe[k]=q['empty']-q['misleading']
    return b,safe


def read(bundle,lock):
    require(set(bundle)=={'manifest','panels'},'bundle')
    m=bundle['manifest']
    require(sha(lock) and digest(canonical(m))==lock,'precommit')
    require(m['protocol']=='G2-v2' and m['claim']=='representation' and m['arms']==ARMS
            and m['stage']=='confirmation' and m['margin']==.05,'claim')
    require(type(m['n']) is int and m['n']>0 and type(m['goals']) is int and 1<=m['goals']<=65536
            and type(m['cap']) is int and m['cap']>0,'plan')
    require(len(set(m['panels']))==len(m['panels'])==len(bundle['panels'])==2,'panels')
    require(set(m['implementation'])==set(ARMS) and all(map(sha,m['implementation'].values()))
            and m['implementation']['identity']==m['implementation']['live'],'implementations')
    require(all(sha(m[k]) for k in ('prior','split','registration','source_reader')),'design')
    require(isinstance(m['commit'],str) and re.fullmatch('[a-f0-9]{40}',m['commit']),'source')
    panels=[]
    seen=set()
    for pid,raw in zip(m['panels'],bundle['panels'],strict=True):
        require(set(raw)=={'id','manifest','units'} and raw['id']==pid and raw['manifest']==lock
                and len(raw['units'])==m['n'],'panel membership')
        blocks=[]
        risks=[]
        for i,unit in enumerate(raw['units']):
            require(unit['id']==[pid,i],'unit order')
            b,s=decode(unit,m)
            for key in ('history','generator','traces'):
                tag=key,unit[key]
                require(tag not in seen,'duplicate '+key)
                seen.add(tag)
            blocks.append(b)
            risks.append(s)
        for k in ('keep','relabel'):
            require(interval([r[k] for r in risks],252)[2]<.02,'misleading transfer')
        panels.append(dict(id=pid,manifest=lock,blocks=blocks))
    require(evaluate(m,panels)=='independent review required','statistical screen')
    # Recheck with the four additional adverse-transfer comparisons.
    for panel in panels:
        values={}
        for b in panel['blocks']:
            for key,x,bound in contrasts(b,m):
                values.setdefault((key,bound),[]).append(x)
        require(2*len(values)+4==252,'contrast count')
        for (key,bound),xs in values.items():
            _,lo,hi=interval(xs,252)
            require(lo>=bound if key[-1]=='loss' else lo>bound,'joint bounds')
            if key[-1]=='equivalence':
                require(hi<.01,'joint sham')
    return m


if __name__=='__main__':
    read(json.loads(Path(sys.argv[1]).read_bytes()),sys.argv[2])
    print('independent review required')

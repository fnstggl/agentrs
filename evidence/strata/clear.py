"""Assess locked, cold and protected programs through the independent D01 process."""
import base64
import json
import lzma
import resource
import subprocess
import sys
from time import monotonic
from lab.graph import check
from work.route import canonical,commit_once,digest
from . import market,bid,compile as graph,register,model
from .distill import cpu
from .acquire import TMP,ROOT,host,sha
from .market import PANEL,program


def specs(f):
    values={k:graph.OLD if f['keep'] else g for k,g in f['raw'].items()}
    for name in f['hashes']:
        if name.startswith('raw_'):
            values[name]=f['raw'][name[4:]]
    check(set(values)==set(f['hashes']))
    return values


def grade(paths,fits,ref,flip,words):
    targets=[[w,host.read(ref,flip,w)] for w in words]
    judge={}
    for n in ('16','32'):
        store={}
        plans=[]
        codes=[]
        cases={}
        for b,d in paths.items():
            rows=d['after']['paid'][:int(n)]
            check(len(rows)==int(n))
            values={'reference':ref}
            for cap in (['16'] if n=='16' else ['16','32']):
                f=fits[sha(rows[:int(cap)])]
                suffix='' if cap=='16' else cap
                for name,v in specs(f).items():
                    check(market.export(v)==f['hashes'][name])
                    values[name+suffix]=v
            ids={}
            for name,v in values.items():
                if v is None:
                    check('exact' in name)
                    ids[name]=None
                    continue
                code=program(v).dump()
                if code not in store:
                    store[code]=len(codes)
                    codes.append(code)
                    plans.append(v)
                ids[name]=store[code]
            cases[b]=[rows,ids]
        t=cpu()
        run=subprocess.run([sys.executable,'-m','strata.judge'],input=canonical([codes,cases,targets]),
                   stdout=subprocess.PIPE,check=True)
        scores,work=json.loads(run.stdout)
        judge[n]=dict(work,all_cpu=cpu()-t)
        memo={}
        for b,a in scores.items():
            check(a['reference']['iid']==a['reference']['smooth']==[512,0])
            for name,i in cases[b][1].items():
                score=a[name]
                check(score['head']==flip)
                if i is None:
                    check(score['missing'] and score['hash'] is None)
                    continue
                if i not in memo:
                    g=plans[i]
                    y=model.predict([g],words)[0] if isinstance(g,list) else register.forecast(g,words)
                    memo[i]=digest((64-y if flip else y).astype('u1').tobytes())
                check(score['hash']==digest(codes[i].encode()) and score['pred']==memo[i])
            d=paths[b]
            if n=='32':
                check(all(a[k]==s for k,s in d['scores']['16'].items()))
            d['scores'][n]=a
    return sha(targets),judge


def unit(h,k):
    tick,start=cpu(),monotonic()
    paths,fits={},{}
    spec,flip=host.group(h)[k]
    for b in bid.POLICIES:
        a,d=market.read(h,k,b)
        check(all(host.read(spec,flip,q)==y for q,y in d['paid']))
        for path,label in ((a,'lock'),(d,'late')):
            ref=path[label]
            if ref['paid'] not in fits:
                check(ref['owner']==b)
                fits[ref['paid']]=market.fit(h,k,path['paid'])
            check(sha(fits[ref['paid']])==ref['seal'])
        paths[b]=dict(before=a,after=d,scores={})
    words=host.goals(h)
    check(len({sha(w) for w in words})==1024)
    goals,cost=grade(paths,fits,spec,flip,words)
    return dict(group=h,kind=k,paths=paths,fits=fits,ref=spec,head=flip,goals=goals,
           judge=cost,cpu=cpu()-tick,wall=monotonic()-start,
           peak=resource.getrusage(0).ru_maxrss,child=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)


def case(h,k):
    p=TMP/f'receive-{h}-{k}.json'
    if not p.exists():
        commit_once(p,canonical(unit(h,k)))
    r=json.loads(p.read_bytes())
    check((r['group'],r['kind'],set(r['paths']))==(h,k,set(bid.POLICIES)))
    for b,d in r['paths'].items():
        check((d['before'],d['after'])==market.read(h,k,b))
    print(h,k,len(r['fits']),round(r['cpu'],2),flush=True)
    return r


def archive(h):
    check(h in PANEL)
    data=[case(h,k) for k in host.KINDS]
    commit_once(ROOT/f'market-{h}.xz.b64',base64.b64encode(lzma.compress(canonical(data)))+b'\n')


if __name__=='__main__':
    if sys.argv[1]=='case':
        case(int(sys.argv[2]),sys.argv[3])
    else:
        for h in map(int,sys.argv[1:]):
            archive(h)

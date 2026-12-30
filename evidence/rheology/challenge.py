"""Independent solver on the original 48 fixed pretraining investigations."""
import base64
import json
import lzma
import resource
import sys
from time import process_time,monotonic
from lab.graph import check
from lab.path_memory import compile_graph
from work.route import canonical,commit_once
from .pilot import ROOT,TMP,deploy
from .host import system,goals
from .inverse import fit


def records(name):
    return list(map(json.loads,lzma.decompress(base64.b64decode(
            (ROOT/(name+'.xz.b64')).read_bytes())).splitlines()))


def archive(name,rows):
    raw=b''.join(canonical(r)+b'\n' for r in rows)
    commit_once(ROOT/(name+'.xz.b64'),base64.b64encode(lzma.compress(raw))+b'\n')


def child():
    usage=resource.getrusage(-1)
    return usage.ru_utime+usage.ru_stime


def solve(row):
    t,w,c=process_time(),monotonic(),child()
    h,k,b=row['group'],row['kind'],row['policy']
    data,specs,stats,caps=row['paid'],{},{},{}
    for n in (16,32):
        key=str(n)
        tick=process_time()
        specs[key],s=fit(data[:n])
        stats[key]=dict(s,cpu=process_time()-tick,acquisition=row['history'][n-3]['cost'])
        check(s['words']+stats[key]['acquisition']<=10000000)
        caps[key]=deploy({z:compile_graph(a) for z,a in specs.items()},data[:n],goals(h),system(h,k))
        check(caps[key]['gold']==row['caps'][key]['gold'])
    check(caps['16']['outputs']['16'][0]==caps['32']['outputs']['16'][0])
    return dict(group=h,kind=k,policy=b,specs=specs,caps=caps,stats=stats,
                cpu=process_time()-t,wall=monotonic()-w,child=child()-c,peak=resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    TMP.mkdir(exist_ok=True)
    rows=[]
    for i,r in enumerate(records('screen')):
        f=TMP/f'challenge-{i}.json'
        if not f.exists():
            commit_once(f,canonical(solve(r)))
        rows.append(json.loads(f.read_bytes()))
        print(i,rows[-1]['caps']['32']['score'],flush=True)
    archive('challenge',rows)

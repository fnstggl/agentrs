"""Fresh encodings, same software. Keep learner and host separated."""
from pathlib import Path
import random,json
from panel import require,HERE,MODES
import protocol as panel
from sources import jobs,tape
from audit import grade
from concurrent.futures import ThreadPoolExecutor
from archive import pack


def cases():
    for name,b,f in jobs():
        a=random.Random(84111+b).sample('012345',6)
        def response(w,f=f,a=a):
            return f(''.join(a[int(x)] for x in w))
        yield name,b+4,response


def path(name,b,m):
    return HERE/f'{name}{b}{m}.json'


def run():
    for name,b,f in cases():
        for m in MODES:
            p=path(name,b,m)
            if p.exists():
                raise FileExistsError(p)
            result=panel.run(m,b,f,'port2.js')
            with p.open('x') as stream:
                stream.write(json.dumps(result,separators=(',',':'))+'\n')
            print(p.name,p.stat().st_size,flush=True)


def requests():
    for name,b,f in cases():
        base,qs=tape(b)
        held=[f(w) for w in qs]
        for m in MODES:
            r=json.loads(path(name,b,m).read_text())
            rows=[[w,f(w)] for w in base[:8]+[q['w'] for q in r['log']]+base[16:]]
            require(len(set(w for w,y in rows))==32)
            for e,row in zip(r['log'],rows[8:16],strict=True):
                require([e['w'],e['y']]==row)
                if e.get('proof'):
                    h=e['proof']
                    require(f(h['p']+h['x'])[-1]==h['observed']!=h['prior']==f(h['q']+h['x'])[-1])
            lock=r['lock']
            require(lock['raw']==lock['restore'])
            for n in (16,32):
                arms={m:lock['raw']}
                if n==32:
                    arms[m+'_revised']=r['revised']['raw']
                if m=='primary':
                    for q in ('cut','sham','restore','target'):
                        if q in lock:
                            arms[q]=lock[q]
                    arms.update({q:c['raw'] for q,c in r['base'].items()})
                    if n==32:
                        arms.update({q+'_new':c['raw'] for q,c in r['fresh'].items()})
                for a,raw in arms.items():
                    yield name,b,n,a,raw,rows[:n],qs,held


if __name__=='__main__':
    import sys
    if sys.argv[1]=='run':
        run()
    elif sys.argv[1]=='grade':
        with ThreadPoolExecutor(max_workers=3) as ex:
            for r in ex.map(grade,requests()):
                print(json.dumps(r,separators=(',',':')),flush=True)
    elif sys.argv[1]=='pack':
        pack([path(n,b,m).name for n,b,_ in cases() for m in MODES]+['grades2.jsonl'],'seconddata')
    else:
        raise ValueError('unknown')

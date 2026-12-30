"""A separate host reveals answers to the JS child after a committed request."""
import hashlib
import json
from pathlib import Path
import subprocess
import time
from sources import jobs, tape

HERE = Path(__file__).resolve().parent
MODES = ('primary', 'ordinary', 'passive', 'first', 'short', 'blind')


def require(ok):
    if not ok:
        raise ValueError('invalid transcript')


def run(mode, block, answer):
    startup = time.perf_counter()
    base = next(tape(block))
    used = set(base[:8]+base[16:])
    bills = [0, 0]
    def label(w):
        t=time.process_time_ns()
        y=answer(w)
        bills[0]+=len(w)
        bills[1]+=time.process_time_ns()-t
        return y
    with subprocess.Popen(['node', 'port.js'], cwd=HERE, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as child:
        def send(data):
            child.stdin.write(json.dumps(data)+'\n')
            child.stdin.flush()
        def read():
            return json.loads(child.stdout.readline())
        try:
            send(dict(mode=mode, first=[[w,label(w)] for w in base[:8]], spares=base[8:]))
            decisions=[]
            for j in range(8):
                event=read()['event']
                w=event['w']
                require(len(w)==12 and set(w)<=set('012345') and w not in used)
                if mode=='passive':
                    require(w==base[j+8])
                for y in event['predictions']:
                    require(len(y)==12 and set(y)<=set('01'))
                used.add(w)
                y=label(w)
                decisions.append((event,y))
                send(y)
            lock=read()['lock']
            require(len(used)==32 and bills[0]==192)
            send([[w,label(w)] for w in base[16:]])
            result=read()['result']
            require(result['lock']==lock and child.wait(timeout=120)==0)
            for (event,y),r in zip(decisions,result['log'],strict=True):
                require(r['y']==y and all(r[k]==v for k,v in event.items()))
            result['host']=dict(prefixes=bills[0],cpu_ns=bills[1],
                                elapsed=time.perf_counter()-startup,
                                sha16=hashlib.sha256(json.dumps(lock,sort_keys=True).encode()).hexdigest())
            return result
        finally:
            if child.poll() is None:
                child.kill()


if __name__=='__main__':
    for name,b,f in jobs():
        for mode in MODES:
            path=HERE/f'{name}{b}{mode}.json'
            if path.exists():
                raise FileExistsError(path)
            r=run(mode,b,f)
            with path.open('x') as stream:
                stream.write(json.dumps(r,separators=(',',':'))+'\n')
            print(path.name,r['lock']['size'],r['lock']['status'],path.stat().st_size,flush=True)

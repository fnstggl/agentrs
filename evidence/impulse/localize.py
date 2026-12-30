"""Fixed cap replay. No new problems or purchases. Preserve every terminal path."""
from panel import host,subprocess,sys,np,json,hashlib,time,infer,direct,require
from search import fields,output,simple,pick,graph
from regrade import unpack
from collections import Counter

CHAINS,STEPS=128,4096

def solve(tape,m,order):
    require(m in (simple,((0,1,1),(0,1,0))))
    data=f'{len(tape)} {len(m)-1} {order} {CHAINS} {STEPS}\n'
    data+=''.join(' '.join(map(str,(*w,y)))+'\n' for w,y in tape)
    start=time.monotonic_ns()
    lines=subprocess.check_output(['./inv2'],input=data,text=True).splitlines()
    elapsed=time.monotonic_ns()-start
    a=np.array([list(map(int,x.split())) for x in lines[:-1]])
    require(a.shape==(CHAINS,33))
    paths=a[:,:32].reshape(CHAINS,2,16)
    require(paths.min()>=0 and paths.max()<=11 and np.abs(np.diff(paths,axis=-1)).max()<=1)
    v=fields(paths)
    w=np.array([x for x,_ in tape])
    y=np.array([z for _,z in tape])
    err=((output(m,v[:,w])-y)**2).sum(1)
    require(np.array_equal(err,a[:,-1]))
    good=v[err==err.min(),:192]
    best=int((good@(2*good.mean(0)-1)).argmax())
    raw=good[best].astype(int).tolist()
    sol=pick(raw,m,tape)
    contrast=np.count_nonzero(good!=good[best],axis=1)
    other=good[contrast.argmax()].astype(int).tolist()
    reject,same,count=map(int,lines[-1].split())
    expected=(sum([11,13,15,16]) if order else 4*len(tape))*(STEPS//4+1)+len(tape)
    require(count==CHAINS*expected)
    return dict(raw=raw,alternate=other,protected=sol['protected'],fit=int(err.min()),
        solutions=len(np.unique(good,axis=0)),diameterFromLock=int(contrast.max()),
        terminal=a.tolist(),rejected=reject,unchanged=same,wallNS=elapsed,forecasts=count,
        graph=graph(m,sol['mask']),alternateGraph=graph(m,other))

def main(group,judge):
    prefix=None
    for row in unpack('grades'):
        if row['h']!=group:continue
        h,k=group,row['kind']
        flip=row['receipt'][0]['raw']==64
        tape=[(tuple(r['question']),64-r['raw'] if flip else r['raw']) for r in row['receipt']]
        if k=='recovery':require(tape[:8]==prefix)
        prefix=tape[:8]
        m,_=infer(tape[:16])
        require(m==direct(tape[:16]))
        arms={'eight':solve(tape[:8],simple,0),'carry':solve(tape[:16],m,1),
              'restart':solve(tape[:16],m,0),'fresh':solve(tape,m,0)}
        words=host.goals(h)
        truth=np.array([host.read(*host.group(h)[k],x) for x in words])
        for name,a in arms.items():
            for variant in ('graph','alternateGraph'):
                judge.stdin.write(json.dumps([a[variant],64*int(flip),words])+'\n')
                judge.stdin.flush()
                pred=np.array(json.loads(judge.stdout.readline()))
                err=np.abs(pred-truth).reshape(2,512)
                a[variant+'Score']=[(err==0).sum(1).tolist(),err.sum(1).tolist(),
                    hashlib.sha256(pred.astype('<i2').tobytes()).hexdigest()]
        print(json.dumps(dict(h=h,k=k,arms=arms),separators=(',',':')),flush=True)
if __name__=='__main__':
    with subprocess.Popen([sys.executable,'-I','-B','deploy.py'],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,text=True) as judge:
        for h in range(int(sys.argv[1]),int(sys.argv[2])):main(h,judge)
        judge.stdin.close()
        require(judge.wait()==0)

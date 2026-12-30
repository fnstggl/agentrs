from residual import *
from photo import process,examples
from photo_check import canonical,source
import sys,subprocess

def live(tape,i,s,w,method,blind=False):
    logs=[]
    memory=()
    for n,size in [(8,6),(12,8),(16,14)]:
        state=search(tape,w,method,size,memory)
        logs.append(state)
        memory=state['retained']
        if n==16:break
        offer=experiment(state,[8871,i,n],blind)
        state['offer']=offer
        y=process(i,s,offer['x'])
        state['y']=y
        tape=tape+list(zip(offer['x'],y))
    return logs,tape

def one(r,w):
    i,s=r['i'],r['side']
    first=r['first']
    original=first+[list(z) for e in r['trace'][:-1] for z in zip(e['offer']['words'],e['reply'])]
    active,tape=live(first,i,s,w,'learn')
    default,_=live(first,i,s,w,'learn',True)
    uniform,_=live(first,i,s,w,'mass')
    locks=dict(live=active[-1],passive=default[-1],uniform=uniform[-1])
    for name,data,kind in [('original',original,'learn'),('fresh',tape,'learn'),
        ('reverse',tape[:1]+tape[:0:-1],'learn'),('mass',tape,'mass')]:
        locks[name]=search(data,w,kind,28)
    frozen=emit(locks['live']['chosen'])
    enlarged=tape+r['extra']
    locks['full']=search(enlarged,w,'learn',28)
    locks['full_mass']=search(enlarged,w,'mass',28)
    bodies={k:emit(t['chosen']) for k,t in locks.items()}
    bodies.update({m:emit(locks['live']['chosen'],m) for m in ['cut','sham','restore']})
    assert bodies['restore']==bodies['live']==frozen
    q=examples(i)[2]
    words=[x for x,y in enlarged]+q
    out=json.loads(subprocess.check_output([sys.executable,'-IB','../deliberation/fresh.py'],
          input=json.dumps([list(bodies.values()),words]),text=True))
    truth=np.array([y for x,y in enlarged]+process(i,s,q))
    grade={}
    for k,h in zip(bodies,out):
        p=np.array(h)[:,-1]
        if k in locks:assert np.array_equal(run(locks[k]['chosen'],np.array(words,np.int16)),p)
        grade[k]=[int(np.sum(p[32:]+(truth[:n]-p[:n])[0]==truth[32:])) for n in (16,32)]
    return dict(i=i,side=s,active=active,passive=default,uniform=uniform,
        locks={k:v for k,v in locks.items() if k not in ['live','passive','uniform']},grades=grade)

if __name__=='__main__':
    w=[np.array(v,'f') for v in json.load(open('binding.json'))['params']]
    for r in map(json.loads,open('photo.jsonl')):
        print(json.dumps(one(r,w),separators=(',',':')),flush=True)

"""Half-period projections and finite orientation lifts from paid ink totals."""
from collections import Counter
import ctypes as ct
from functools import lru_cache
from math import comb
import os
import time

import numpy as np

MAXS=1<<20
MAXL=430080
DIRECTIONS=(1,8,11,14,17,3,10,19,2,13,12)
STATIC={1:tuple((t,t) for t in DIRECTIONS[:5])+((2,10),(3,19),(12,13),(15,26),(21,9),(28,17)),
        2:tuple((0,t) for t in DIRECTIONS)}
HALVES=(32,4,36)
PROBES=[(i,j) for i in range(32) for j in range(i,32) if j]
PROFILES=[(a,b) for a in range(9,24) for b in range(1,13)]
DEFAULT=list(range(17))


@lru_cache(1)
def lib():
    dll=ct.CDLL(os.environ['COATING_QUOTIENT_LIB'])
    p=ct.c_void_p
    i=ct.c_int32
    dll.quotient_search.argtypes=[i,i,i,p,p,p]
    dll.quotient_lift.argtypes=[i,i,ct.c_uint64,p]
    dll.quotient_sample.argtypes=[i,i,i,p,p,p]
    dll.quotient_project.argtypes=[i,i,p,i,p,p]
    dll.quotient_counts.argtypes=[i,i,p,i,p,p]
    return dll


def project(x,h):
    r,c=divmod(x,8)
    if h==32:
        return x
    if h==4:
        return c*8+r
    if h==36:
        return r*8+(c+r)%8
    raise ValueError('basis')


def unproject(x,h):
    r,c=divmod(x,8)
    return r*8+(c-r)%8 if h==36 else project(x,h)


def paired(h,t,s):
    return [project(u,h) for v in (0,t,s) for u in (v,v+32)]


def search(n,coat,rows,work):
    q=np.ascontiguousarray(rows,dtype=np.uint8)
    if q.shape!=(len(rows),3):
        raise ValueError('search shape')
    out=np.empty(MAXS,dtype='u8')
    costs=np.zeros(6,dtype='u8')
    k=lib().quotient_search(n,coat,len(q),q.ctypes.data,out.ctypes.data,costs.ctypes.data)
    for key,val in zip(('occupancies','overlaps','placements','placement_checks',
                        'canonical_checks','projected_solutions'),costs):
        work[key]+=int(val)
    if k==-2:
        work['placement_cap_hits']+=1
    elif k<0:
        raise ValueError('projection')
    if costs[-1]>MAXS:
        work['reservoir_hits']+=1
    return out[:min(int(costs[-1]),MAXS)].copy()


def expand(n,coat,key,work):
    out=np.empty(MAXL,dtype='u8')
    k=lib().quotient_lift(n,coat,int(key),out.ctypes.data)
    if k<0:
        raise ValueError('lift')
    work['expanded']+=k
    return out[:k]


def volume(n,coat):
    return (comb(n,17-n) if coat==1 else 1)*(1<<(2*n-18))


def sample(n,coat,bank,rng,m,work):
    ids=rng.integers(len(bank),size=m)
    ranks=rng.integers(volume(n,coat),size=m,dtype='u4')
    rows=np.ascontiguousarray(bank[ids],dtype='u8')
    out=np.empty(m,dtype='u8')
    if lib().quotient_sample(n,coat,m,rows.ctypes.data,ranks.ctypes.data,out.ctypes.data):
        raise ValueError('sample')
    work['draws']+=m
    return out


def predicted(coat,bank,words,work,quotient=False):
    src=np.ascontiguousarray(bank,dtype='u8')
    if src.ndim!=1 or not 1<=len(bank)<=MAXS or not 1<=len(words)<=2048:
        raise ValueError('forecast dimensions')
    if quotient:
        func=lib().quotient_project
        q=np.ascontiguousarray(words,dtype='u1')
        if q.shape!=(len(words),2):
            raise ValueError('projection shape')
        work['quotient_forecasts']+=len(words)*len(bank)
    else:
        func=lib().quotient_counts
        q=np.zeros((len(words),13),dtype='u1')
        for j,w in enumerate(words):
            q[j,0]=len(w)
            q[j,1:len(w)+1]=w
        work['print_forecasts']+=len(words)*len(bank)
        work['shifted_impressions']+=sum(map(len,words))*len(bank)
    out=np.empty((len(words),len(bank)),dtype='u1')
    if func(len(src),coat,src.ctypes.data,len(q),q.ctypes.data,out.ctypes.data):
        raise ValueError('invalid forecast')
    return out


def constraints(n,coat,mass):
    if coat==1:
        return [[i,j,v] for (i,j),v in zip(STATIC[1],mass)]
    return [[j,0,(4*n+34-v)//2] for (i,j),v in zip(STATIC[2],mass)]


def meter(a,b,m):
    return b+(a*m+4)//8


def undo(a,b,y):
    x=(8*(y-b)+a//2)//a
    if x<17 or x>102 or meter(a,b,x)!=y:
        return None
    return x


def detect(words,ys):
    # A third run with six alternating positions separates the cheap controls.
    if ys[0]==ys[1]:
        if ys[2]>110:
            return 'Offset',None,None
        return 'Single',32,3
    profile=[(a,b) for a,b in PROFILES if ys[0]==meter(a,b,17) and ys[1]==meter(a,b,34)]
    if len(profile)!=1:
        raise ValueError('invalid opening')
    a,b=profile[0]
    if meter(a,b,102)==ys[2]:
        return 'Keep',None,None
    marks=[]
    for i,h in enumerate(HALVES):
        if len(words)==i+2:
            return 'marker',h,None
        if words[i+2]!=[0,h]*3:
            raise ValueError('marker mismatch')
        v=undo(a,b,ys[i+2])
        if not v or v%4 or not 36<=v<=68:
            raise ValueError('double marker')
        marks.append((v//4,h))
        if max(marks)[0]>=14:
            break
    n,h=max(marks,key=lambda x:x[0])
    return 'Double',h,2+len(marks)


def fixed_profiles(coat,h,start,ys,work):
    marker=HALVES.index(h)+2
    fixed=ys[start:start+11]
    for a,b in PROFILES:
        work['scale_checks']+=1
        if meter(a,b,17)!=ys[0] or meter(a,b,17*coat)!=ys[1]:
            continue
        mark=undo(a,b,ys[marker])
        if mark is None or mark%(2*coat):
            continue
        n=mark//(2*coat)
        if not 9<=n<=17:
            continue
        mass=[undo(a,b,y) for y in fixed]
        cap=64 if coat==1 else 102
        if any(x is None or x%2 or x<mark or x>cap for x in mass):
            continue
        rows=constraints(n,coat,mass)
        if any(v<0 or v>17 for i,j,v in rows) and coat==2:
            continue
        work['scale_searches']+=1
        bank=search(n,coat,rows,work)
        if len(bank):
            yield (a,b,n),bank


def translate(bits,pos):
    # Only used on projected masks, independently of the native forecast.
    r,c=divmod(pos,8)
    out=0
    for i in range(32):
        t,s=divmod(i,8)
        if bits>>i&1:
            out|=1<<(8*((t+r)%4)+(s+c)%8)
    return out


def orbit_filter(shapes,key,coat,work):
    if coat==2:
        return shapes
    # A periodic quotient may yield multiple representatives after lifting.
    # Require minimal full mask among translations stabilizing the quotient.
    for t in range(1,32):
        if translate(key,t)!=key:
            continue
        work['stabilizer_checks']+=len(shapes)
        r,c=divmod(t,8)
        mask=np.uint64(0x0101010101010101*((1<<c)-1))
        q=shapes
        if r:
            q=(q<<(8*r))|(q>>(64-8*r))
        if c:
            q=((q<<c)&~mask)|((q>>(8-c))&mask)
        singles=(q^(q>>32))&0xffffffff
        first=singles&(-singles)
        canon=np.where((q&first)!=0,q,((q<<32)|(q>>32)))
        shapes=shapes[shapes<=canon]
    return shapes


def real_line(mask,h):
    return sorted(project(j,h) for j in range(64) if mask>>j&1)


def shaped(w,h):
    return [unproject(x,h) for x in w]


def parsed(w,h):
    q=shaped(w,h)
    if (len(q)==6 and q[:2]==[0,32] and q[2]<32 and q[4]<32
        and q[3]==q[2]+32 and q[5]==q[4]+32):
        return (q[2],q[4])
    return None


def prune(a,b,coat,bank,rows,work,projected):
    for w,y in rows:
        if not len(bank):
            break
        v=undo(a,b,y)
        if v is None:
            return bank[:0]
        result=predicted(coat,bank,[w],work,projected)[0]
        work['filters']+=len(bank)
        bank=bank[result==v]
    return bank


def menu(seed):
    rng=np.random.default_rng(14281+seed)
    words=[]
    for i in range(1024):
        size=3+i%4 if i<384 else 6
        w=rng.integers(0,64,size=size).tolist()
        w[0]=0
        if 384<=i<640:
            for j in range(1,size):
                r,c=divmod(w[j-1],8)
                w[j]=((r+int(rng.integers(-1,2)))%8)*8+((c+int(rng.integers(-1,2)))%8)
        elif 640<=i<768:
            w=w[:3]*2
        words.append(w)
    return words


def practice():
    rng=np.random.default_rng(146872)
    words=[]
    for i in range(320):
        w=rng.integers(0,64,size=8+i%5).tolist()
        if i>=160:
            for j in range(1,len(w)):
                r,c=divmod(w[j-1],8)
                w[j]=((r+int(rng.integers(-1,2)))%8)*8+((c+int(rng.integers(-1,2)))%8)
        words.append(w)
    return words


def head(m,y):
    return np.linalg.lstsq(np.column_stack((np.ones(len(m)),m)),y,rcond=None)[0]


def rounded(m,h):
    return np.floor(np.maximum(0,m*h[1]+h[0])+.5+1e-9).astype(int)


def calibrate(a,b,old,y,choices,targets,work):
    # Optimize the largest unrounded extrapolation error. The error is
    # affine before rounding, so the extrema lie at the endpoints.
    vals=np.unique(choices)
    work['calibration_options']+=len(vals)
    best=None
    for v in vals.tolist():
        h=head(old+[v],y+[meter(a,b,v)])
        score=max(abs(h[0]-b+(h[1]-a/8)*u) for u in targets)
        if best is None or score<best[0]:
            best=score,v
    return choices.index(best[1])


def control(kind,words,ys,work):
    def measure(w):
        return 17*sum(int(kind=='Keep' or i==0 or x!=w[i-1]) for i,x in enumerate(w))
    old=list(map(measure,words))
    profiles=[(a,b) for a,b in PROFILES if [meter(a,b,x) for x in old]==ys]
    work['scale_checks']+=len(PROFILES)
    if len(profiles)!=1:
        raise ValueError('control profile')
    idx=calibrate(*profiles[0],old,ys,[17*i for i in range(1,7)],(17,204),work)
    return list(range(idx+1))


LIFT_CAP=2000000
BANK_CAP=1048576


class Session:
    def __init__(self,coat,h,start,words,ys,work):
        self.coat=coat
        self.h=h
        self.start=start
        if words[start:start+11]!=[paired(h,i,j) for i,j in STATIC[coat]]:
            raise ValueError('fixed queries')
        self.before=tuple((tuple(w),y) for w,y in zip(words[:start+11],ys[:start+11]))
        self.groups=dict(fixed_profiles(coat,h,start,ys,work))
        self.full=False
        self.saturated=bool(work['placement_cap_hits'] or work['reservoir_hits'])
        self.advance(words,ys,work)

    def applies(self,words,ys):
        n=len(self.before)
        return len(words)>=n and self.before==tuple(
            (tuple(w),y) for w,y in zip(words[:n],ys[:n]))

    def post(self,words,ys):
        return [(shaped(words[i],self.h),ys[i])
                for i in (*range(2,self.start),*range(self.start+11,len(words)))]

    def advance(self,words,ys,work):
        m=len(self.before)
        if not self.applies(words,ys):
            raise ValueError('unrelated history')
        if self.full:
            tail=[(shaped(w,self.h),y) for w,y in zip(words[m:],ys[m:])]
            self.apply(tail,work)
        else:
            tail=[(parsed(w,self.h),y) for w,y in zip(words[m:],ys[m:])]
            self.apply([(u,v) for u,v in tail if u is not None],work)
            if self.volume()<=LIFT_CAP or any(u is None for u,v in tail):
                self.expand_all(words,ys,work)
        if not self.groups:
            raise ValueError('empty evidence support')
        self.before=tuple((tuple(w),y) for w,y in zip(words,ys))
        work['bank_records']=sum(len(v) for v in self.groups.values())
        work['stage']='full' if self.full else 'quotient'
        work['hypotheses_complete']=self.full and not self.saturated
        work['profiles']=[list(k)+[len(v)] for k,v in self.groups.items()]
        work['volume_bound']=self.volume()

    def volume(self):
        return sum(len(rows)*(1 if self.full else volume(n,self.coat))
                   for (a,b,n),rows in self.groups.items())

    def apply(self,tail,work):
        for key,values in list(self.groups.items()):
            a,b,n=key
            values=prune(a,b,self.coat,values,tail,work,not self.full)
            if len(values):
                self.groups[key]=values
            else:
                del self.groups[key]

    def expand_all(self,words,ys,work):
        cost=self.volume()
        if cost>LIFT_CAP:
            raise ValueError('unresolved quotient before ordinary probe')
        result={}
        tail=self.post(words,ys)
        for key,values in self.groups.items():
            a,b,n=key
            chunks=[]
            for r in values:
                arr=expand(n,self.coat,r,work)
                arr=prune(a,b,self.coat,arr,tail,work,False)
                if len(arr):
                    chunks.append(orbit_filter(arr,int(r),self.coat,work).copy())
            if chunks:
                bank=np.concatenate(chunks)
                if len(bank)>BANK_CAP:
                    # Stay projected until further paired observations.
                    if any(parsed(w,self.h) is None for w in words[self.start+11:]):
                        raise ValueError('unresolved lift')
                    work['delayed_lift']+=1
                    return
                if len(bank):
                    result[key]=bank
        self.full=True
        self.groups=result

    def sample(self,rng,amount,work):
        sizes=np.array([len(rows)*(1 if self.full else volume(n,self.coat))
                        for (a,b,n),rows in self.groups.items()],dtype=np.int64)
        total=int(sizes.sum())
        if self.full and total<=amount:
            return self.groups
        chosen=rng.multinomial(amount,sizes/total)
        groups={}
        for (key,values),k in zip(self.groups.items(),chosen.tolist()):
            if not k:
                continue
            if self.full:
                groups[key]=values[rng.choice(len(values),k,replace=k>len(values))]
            else:
                groups[key]=sample(key[2],self.coat,values,rng,k,work)
        return groups

    def ask(self,words,ys,work):
        n=len(words)
        if self.full and self.volume()==1:
            (a,b,_),value=next(iter(self.groups.items()))
            lines=menu(n)
            counts=predicted(self.coat,value,lines,work)[:,0].tolist()
            pos=calibrate(a,b,[undo(a,b,y) for y in ys],ys,counts,
                          (17*self.coat,64*self.coat),work)
            return [project(k,self.h) for k in lines[pos]],'calibration'
        rng=np.random.default_rng(77071+n)
        if self.full:
            choices=menu(n)
            groups=self.sample(rng,768,work)
        else:
            choices=PROBES
            groups={k:(v if len(v)<=1024 else v[rng.choice(len(v),1024,replace=False)])
                    for k,v in self.groups.items()}
        values=[]
        for (a,b,_),rows in groups.items():
            pred=predicted(self.coat,rows,choices,work,not self.full)
            values.append(meter(a,b,pred.astype('i4')))
        scores=np.column_stack(values)
        m=len(choices)
        hist=np.bincount((scores+320*np.arange(m)[:,None]).ravel(),minlength=m*320).reshape(m,320)
        p=hist/scores.shape[1]
        h=-(p*np.log2(np.maximum(p,1e-20))).sum(axis=1)
        i=int(h.argmax())
        work.update(menu=m,menu_models=scores.shape[1],estimated_bits=float(h[i]))
        if self.full:
            return [project(k,self.h) for k in choices[i]],'mixed'
        if h[i]<1e-10:
            raise ValueError('inseparable quotient under cap')
        return paired(self.h,*choices[i]),'paired'

    def select(self,words,ys,work):
        rng=np.random.default_rng(157263)
        if self.full:
            groups=self.sample(rng,768,work)
        else:
            groups={}
            for _ in range(8):
                for key,rows in self.sample(rng,4096,work).items():
                    a,b,n=key
                    valid=prune(a,b,self.coat,rows,self.post(words,ys),work,False)
                    if len(valid):
                        groups.setdefault(key,[]).append(valid)
                if sum(sum(map(len,parts)) for parts in groups.values())>=768:
                    break
            if not groups:
                raise ValueError('no compatible sampled lift')
            merged={key:np.concatenate(parts) for key,parts in groups.items()}
            sizes=np.asarray([len(v) for v in merged.values()])
            groups={}
            k=rng.multinomial(min(768,int(sizes.sum())),sizes/sizes.sum())
            for (key,arr),n in zip(merged.items(),k.tolist()):
                if n:
                    groups[key]=arr[rng.choice(len(arr),n,replace=n>len(arr))]
        work['selection_models']=sum(len(v) for v in groups.values())
        if work['selection_models']==1:
            key,bank=next(iter(groups.items()))
            choice=int(bank[0])
        else:
            jobs=[shaped(w,self.h) for w in practice()]
            work['simulated_lines']=len(jobs)
            pot=[]
            scored=[]
            items=[]
            for key,bank in groups.items():
                a,b,_=key
                h=head([undo(a,b,y) for y in ys],ys)
                v=predicted(self.coat,bank,jobs,work).astype('i4')
                pot.append(meter(a,b,v))
                scored.append(rounded(v,h))
                items.extend((key,int(s)) for s in bank)
            true=np.column_stack(pot)
            fitted=np.column_stack(scored)
            # Sorted row-wise answers give a fast count of values within 1.
            gain=np.zeros(len(items),dtype='i8')
            for i,t in enumerate(np.sort(true,axis=1)):
                gain+=np.searchsorted(t,fitted[i]+2)-np.searchsorted(t,fitted[i]-1)
            best=int(gain.argmax())
            key,choice=items[best]
            work['estimated_success']=float(gain[best]/(len(items)*len(jobs)))
        a,b,n=key
        check=predicted(self.coat,[choice],[shaped(w,self.h) for w in words],work).astype('i4')
        if meter(a,b,check[:,0]).tolist()!=ys:
            raise ValueError('choice failed paid check')
        work['selected_scale']=[a,b]
        return real_line(choice,self.h)


def run(words,replies,ask,cache=None):
    if (len(words)!=len(replies) or not 2<=len(words)<=32 or words[:2]!=[[0],[0,0]]
            or any(type(w) is not list or not 1<=len(w)<=6 or
                   any(type(t) is not int or not 0<=t<64 for t in w) for w in words)
            or any(type(y) is not int or y==0 or (y>0)!=(replies[0]>0) for y in replies)):
        raise ValueError('legal transcript required')
    m=len(words)
    if ask and m==32:
        raise ValueError('budget')
    if not ask and m not in (16,32):
        raise ValueError('selection prefix')
    if m==2:
        return [0,32]*3,dict(phase='marker')
    if words[2]!=[0,32]*3:
        raise ValueError('first marker')
    ys=list(map(abs,replies))
    work=Counter()
    kind,h,start=detect(words,ys)
    if kind=='marker':
        return [0,h]*3,dict(phase='marker')
    work['kind']=kind
    if kind in ('Keep','Offset'):
        if ask:
            return control(kind,words,ys,work),dict(work,phase='control')
        return (kind,DEFAULT.copy()),dict(work,phase='control')
    coat=1 if kind=='Single' else 2
    work['half_period']=h
    if m<start+11:
        return paired(h,*STATIC[coat][m-start]),dict(work,phase='fixed')
    if cache and cache.get('session') and cache['session'].applies(words,ys):
        solver=cache['session']
        work['cached_records']=sum(len(v) for v in solver.groups.values())
        solver.advance(words,ys,work)
    else:
        solver=Session(coat,h,start,words,ys,work)
        if cache is not None:
            cache['session']=solver
    if ask:
        word,phase=solver.ask(words,ys,work)
        return word,dict(work,phase=phase)
    tile=solver.select(words,ys,work)
    return (kind,tile),dict(work,phase='selected')


def measured(words,replies,ask,cache=None):
    start=time.process_time_ns()
    result,stats=run(words,replies,ask,cache)
    return result,dict(stats,cpu_ns=time.process_time_ns()-start)


def solve_with_stats(words,replies):
    return measured(words,replies,False)


def buy_with_stats(words,replies):
    return measured(words,replies,True)


def solve(words,replies):
    return solve_with_stats(words,replies)[0]


def buy(words,replies):
    return buy_with_stats(words,replies)[0]


class Buyer:
    def __init__(self):
        self.cache={}

    def buy_with_stats(self,words,replies):
        return measured(words,replies,True,self.cache)

    def buy(self,words,replies):
        return self.buy_with_stats(words,replies)[0]

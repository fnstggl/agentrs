"""Counterfactual branch reader. Operates on already paid practice and frozen parameters."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch

from survey.review import practice_read as rd, train_read as tr

GROUP = np.arange(100)
FOLDER = Path('survey')
check = rd.check


def archive(label):
    return json.loads(gzip.decompress((FOLDER/f'{label}.json.gz').read_bytes()))


def branches(index,g,d,experience,root):
    a,b,info = rd.paid(root,g,index)
    x = rd.schedule(g,index)
    check(d['index']==index and rd.raw(info)==rd.raw(experience) and
          rd.digest(x.tobytes())==info['orders']==d['orders'],'paid identity')
    check(not np.any(a*b) and info['supervised']==np.count_nonzero(b),'targets')
    check(info['price']==dict(actions=48000,orders=3200,resets=3200,requests=3200,launches=3200,
                               replies=38400,moves=38400),'paid price')
    rd.cost(d['cost'])
    full = (a+b).reshape(100,576)
    paths = rd.positions(x)[:,2:].astype(np.int32)
    depth = np.array(info['caps'])
    check(np.array_equal(depth,rd.split(g,index)[1]),'original cuts')
    cut = np.minimum(depth,25)
    check(np.array_equal(cut,d['prefix']) and d['new_actions']==0 and d['conditional_orders']==13,
          'branch prices')
    where = np.zeros((100,30,576),bool)
    np.put_along_axis(where,paths,True,axis=2)
    visible = np.logical_or.accumulate(where,axis=1)
    check(np.array_equal(visible[GROUP,depth-1],a.reshape(100,576)!=0) and
          np.array_equal(visible[:,-1],full!=0),'original occupancy')
    options = cut[:,None]+np.arange(5)
    sites = paths[GROUP[:,None],options]
    check(rd.digest(sites.tobytes())==d['options'],'candidate order')
    base = visible[GROUP,cut-1]
    for i in GROUP:
        check(len(set((w[0],w[1]) for w in x[i,2:].tolist()))==30,'distinct orders')
    check(np.all(base[GROUP[:,None],sites[:,:,0]]),'candidate anchor')
    gain = (~base[GROUP[:,None,None],sites]).sum(axis=2)
    check(np.isin(gain,(11,12)).all(),'new sites')
    # Compose the known Edge relations on each path outward from its paid anchor.
    tags = full[GROUP[:,None,None],sites]
    parity = np.cumsum(tags[:,:,1:]!=tags[:,:,:-1],axis=-1)&1
    check(np.array_equal(tags[:,:,1:],tags[:,:,:1]*(1-2*parity)),'paid path composition')
    delta = where[GROUP[:,None],options]
    frames = []
    # Base, four one-order injections, four extensions, fifth order alone.
    lengths = []
    for ids in [()]+[(k,) for k in range(4)]+[(k,4) for k in range(4)]+[(4,)]:
        opening = base.copy()
        for step in ids:
            opening |= delta[:,step]
        frames.append(np.where(opening,full,0))
        lengths.append(len(ids))
    frames = np.stack(frames,axis=1).reshape(100,10,24,24)
    check(rd.digest(frames.tobytes())==d['sites'],'occupancy commitment')
    check(sum(lengths)==d['conditional_orders'] and max(cut)+2+max(lengths)<=32,'budget')
    return full,sites,frames,Counter(examples=100,initial_active_orders=int(cut.sum()),
        cut_adjustments=int((cut!=depth).sum()),starts=500,eleven_new=int((gain==11).sum()),
        frames=1000,reused_orders=3200,conditional_orders=100*sum(lengths))


@torch.inference_mode()
def predict(w,frames):
    views = torch.tensor(frames.reshape(-1,24,24),dtype=torch.float32)
    estimates = []
    for t in views.split(50):
        signed = torch.tanh(.25*(tr.forward(w,t)-tr.forward(w,-t))).numpy()
        estimates.append(np.copysign(np.ceil(np.abs(signed)*30),signed).astype(np.int16))
    out = np.concatenate(estimates).reshape(frames.shape)
    out[frames!=0] = frames[frames!=0]*31
    return out


def generate(root,read=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    training = rd.records(FOLDER,'live')
    calibration = archive('calibration')
    values = archive('value')
    check([z['group'] for z in values]==list(range(8)),'groups')
    for g,row in enumerate(values):
        w = tr.saved(root/f'live-{g}',10000)
        prior = calibration[g]
        rd.cost(row['load'])
        check(prior['g']==g and tr.commitment(w)==row['prior']==prior['weight']==
              training[g]['hashes']['10000'],'frozen learner')
        cut = np.asarray(prior['live']['tau'])
        check(cut.shape==(7,) and np.all((0<=cut)&(cut<=900)),'threshold range')
        check(len(row['blocks'])==11,'sets')
        for i,d in enumerate(row['blocks']):
            info = training[g]['records'][i]['experience']
            full,sites,frames,cost = branches(i,g,d,info,root)
            z = predict(w,frames) if read is None else read(g,i)
            check(rd.digest(z.tobytes())==d['forecast'],'confidence lock')
            yield g,i,d,full,sites,frames,z,cost,cut


def square(tags,r):
    # Two separable integer moving sums followed by a single division.
    t = tags.reshape(-1,24,24).astype(np.int64)
    for axis in (1,2):
        t = sum(np.roll(t,shift,axis) for shift in range(-r,r+1))
    return t/(2*r+1)**2


def descriptors(visible,confidence,offers):
    check(visible.shape==confidence.shape and offers.shape[1:]==(4,13),'path dimensions')
    sample = lambda z: z.reshape(len(offers),576)[np.arange(len(offers))[:,None,None],offers]
    mapped = []
    seen = visible!=0
    s = confidence.astype(np.int64)
    means = {r:square(s,r)/31 for r in (1,3)}
    mean_square = {r:square(s*s,r)/961 for r in (1,3)}
    maps = [seen]+[square(seen,r) for r in (1,3,5)]+[1-(s*s)/961]+[
        1-mean_square[r] for r in (1,3)]+[
        mean_square[r]-means[r]*means[r] for r in (1,3)]+[np.abs(means[3])]
    for plane in maps:
        view = sample(plane)
        mapped.extend((view.sum(2)/13,view.max(2),view.min(2)))
    trail = sample(s)
    step = trail[:,:,1:]-trail[:,:,:-1]
    changes = np.sign(trail[:,:,1:])!=np.sign(trail[:,:,:-1])
    mapped.extend([np.abs(step).sum(2)/(12*31),np.abs(step).max(2)/31,
                   (step*step).sum(2)/(12*961),np.std(trail,axis=2)/31,
                   np.abs(trail.sum(2))/(13*31),changes.sum(2)/12])
    return np.stack(mapped,axis=-1).astype(np.float32)


def pairs():
    moves = [(u,v) for u in range(0,9) for v in range(-1,9)
             if (u==0 and v>0) or (v==0 and u>0) or (u==1 and abs(v)==1)]
    left = np.tile(np.arange(576),len(moves))
    dr,dc = np.repeat(moves,576,axis=0).T
    right = (left%24+dc)%24 + 24*((left//24+dr)%24)
    bucket = np.digitize(dr**2+dc**2,[1,2,4,9,16,36],right=True)
    ids = np.minimum(left,right)*576+np.maximum(left,right)
    check(np.all(left!=right) and len(np.unique(ids))==18*576,'unique pairs')
    return left,right,bucket


EDGES = pairs()


def score(full,z,cut):
    # One row per measured unordered pair. A simultaneous phase reversal only
    # affects pinned vs exactly-zero comparisons, where zero resolves negative.
    left,right,bucket = EDGES
    m = full[:,left]*full[:,right]
    bi,ei = np.nonzero(m)
    tag = (m[bi,ei]<0)
    data = z.reshape(len(z),z.shape[1],-1).transpose(0,2,1)
    a,b = data[bi,left[ei]],data[bi,right[ei]]
    pinned = (np.abs(a)>30)|(np.abs(b)>30)
    changes = pinned&((a==0)|(b==0))
    different = np.where(pinned,(a>0)^(b>0),-(a*b)>cut[bucket[ei],None])
    right_now = (tag[:,None]==different)
    starts = np.r_[0,np.cumsum(np.bincount(bi,minlength=len(full)))]
    check(np.all(np.diff(starts)>0),'nonempty score support')
    reduce = lambda q: np.add.reduceat(q,starts[:-1],axis=0,dtype=np.int64)
    return reduce(right_now),np.diff(starts),reduce(right_now^changes),reduce(changes)


def contrast(hits):
    s,d = hits[:,1:5],hits[:,5:9]
    short,late = np.argmax(s,axis=1),np.argmax(d,axis=1)
    row = np.arange(len(s))
    s_on_d,d_on_s = d[row,short],s[row,late]
    return Counter(first_pick_differs=int((short!=late).sum()),
                   delayed_strict_gain=int((s_on_d<d.max(1)).sum()),
                   delayed_strict_loss_immediate=int((d_on_s<s.max(1)).sum()),
                   conflicts=int(((d_on_s<s.max(1))&(s_on_d<d.max(1))).sum()))


def replay(root,read=None):
    counts = {k:Counter() for k in ('train','held')}
    by_group = []
    phase = []
    high = 0.
    for g,i,d,full,options,frames,z,cost,cut in generate(root,read):
        actual = descriptors(frames[:,0],z[:,0],options[:,:4])
        logged = np.array(d['features'])
        check(actual.shape==logged.shape==(100,4,36) and np.isfinite(logged).all() and
              np.array_equal(logged,logged.astype(np.float32)),'feature dimensions')
        deviation = np.abs(actual-logged)
        high = max(high,float(deviation.max()))
        check(high<=1.e-7,'feature difference')
        check(np.array_equal(actual,descriptors(-frames[:,0],-z[:,0],options[:,:4])),
              'phase invariant proposals')
        h,n,neg,ties = score(full,z,cut)
        check(h.tolist()==d['hits'] and n.tolist()==d['den'],'recorded counterfactuals')
        cur = counts['held' if i==10 else 'train']
        cur.update(cost)
        cur.update(contrast(h))
        cur.update(pairs_per_branch=int(n.sum()),pinned_zero_pairs=int(ties.sum()),
                   touched_frames=int(np.count_nonzero(ties)),changed_frames=int(np.count_nonzero(h-neg)),
                   change_first=int((h[:,1:5].argmax(1)!=neg[:,1:5].argmax(1)).sum()),
                   change_late=int((h[:,5:9].argmax(1)!=neg[:,5:9].argmax(1)).sum()))
        if i==10:
            by_group.append(dict(group=g,cases=contrast(h),negative_hits=rd.digest(neg.tobytes())))
            phase.append(neg)
    for c in counts.values():
        c.update(new_paid_actions=0,original_actions=15*c['reused_orders'],
                 counterfactual_actions=15*c['conditional_orders'])
    return dict(counts=counts,held=by_group,max_absolute_feature_error=high),phase


if __name__=='__main__':
    root = Path(sys.argv[1]) if len(sys.argv)>1 else rd.ROOT
    print(rd.raw(replay(root)[0]).decode())

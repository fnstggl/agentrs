"""Grade reconstruction and contrasts isolating ordinary cooling."""
from math import fsum
import json,time
from afterglow.review import read_world as W, read_deploy as G

BUYERS=('plain','cover','single','active','rival')
POINTS=(('16','','16'),('frozen','','32'),('32','-cold','32'))
WALKS=('uniform','likelihood','marginal','shuffled','joint')
ARMS=('anchor','edit')+WALKS


def main():
    tic=time.process_time()
    checked=set()
    extra={}
    values={}
    for b in BUYERS:
        # Reuse the independent lowerer and interpreter for the new deployments.
        v=G.run(W.HERE,'walk',b,checked)
        extra[b]=dict(stats=v['stats'],sha=v['digest'])
        marks=[W.archive(W.HERE,'grade-'+z+'-'+b) for z in ('base','edit','walk')]
        for f,e,w in zip(*marks,strict=True):
            assert f['sha']==e['sha']==w['sha']
            for name,suffix,d in POINTS:
                vals=[f['arms']['reheat-minimum'+suffix][d]['q'],e['arms']['learned'+suffix][d]['q']]
                vals.extend(w['arms'][arm+suffix][d]['q'] for arm in WALKS)
                values[b,w['g'],w['k'],name]=vals
    q={}
    contrasts={}
    for law in W.KINDS:
        for name,_,_ in POINTS:
            units=[]
            means=[]
            for g in range(W.FIRST,W.FIRST+8):
                units.append([fsum(values[b,g,law,name][i] for b in BUYERS)/5 for i in range(len(ARMS))])
            for b in BUYERS:
                arr=[values[b,g,law,name] for g in range(W.FIRST,W.FIRST+8)]
                means.append([fsum(v)/8 for v in zip(*arr)])
            avg=[fsum(v)/8 for v in zip(*units)]
            q[f'{law}/{name}']=means+[avg]
            if law in ('Trail','Fade'):
                for a,b in [('uniform','anchor')]+[('joint',r) for r in ARMS[:-1]]:
                    diff=[s[ARMS.index(a)]-s[ARMS.index(b)] for s in units]
                    contrasts[f'{law}/{name}/{a}-{b}']=dict(mean_pp=fsum(diff)*100/8,
                         positive=sum(x>1.e-12 for x in diff),negative=sum(x< -1.e-12 for x in diff))
    print(json.dumps(dict(arms=ARMS,buyers=BUYERS+('average',),means=q,differences=contrasts,
       grades=extra,check_cpu=time.process_time()-tic),sort_keys=True,indent=1))


if __name__=='__main__':
    main()

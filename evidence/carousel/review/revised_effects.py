"""Post-selection pairing only. The grade archives are inputs to this calculation."""
from collections import defaultdict
from pathlib import Path
import json
import sys
if __package__:
    from . import sequence_read as s
else:
    import sequence_read as s


def summarize(pairs):
    # Multiple buyers on one device are paired measures.
    grouped=[0]*8
    up=down=left=right=0
    for group,a,b in pairs:
        left+=a
        right+=b
        up+=int(b>a)
        down+=int(b<a)
        grouped[group]+=b-a
    return [len(pairs),left,right,up,down,grouped]


def hits(m,cap,score,fit):
    z=score['arms'][m][cap]
    s.ensure(z['artifact']==fit['arms'][m]['sha'],'artifact match')
    q=0 if not z['ok'] else sum(z['strata'])
    s.ensure(q==256*z['q'],'stored grade')
    return q


def run(root):
    pairs=defaultdict(list)
    methods=['learned','learned-paid','marginal','marginal-paid','exchange','exchange-paid']
    protected=0
    for b in s.BUYERS:
        stages=[s.unpack(root,f'{name}-{b}')for name in
                ('assembly','revised','grade-assembly','grade-revised')]
        for i,group in enumerate(zip(*stages,strict=True)):
            old,new,left,right=group
            s.ensure(len({(z['g'],z['k'],z['sha']) for z in group})==1 and left['goals']==right['goals'],'paired cases')
            h=i//5
            for label,suffix,n in [('16','','16'),('frozen','','32'),('fresh','-cold','32')]:
                for method in methods:
                    m=method+suffix
                    a=hits(m,n,left,old)
                    z=hits(m,n,right,new)
                    if old['k'] in s.NAMES[:2]:
                        s.ensure(a==z==256,'protected')
                        protected+=1
                    else:
                        pairs[method+'/'+label].append((h,a,z))
                        if method.startswith('learned'):
                            pairs[method+'/'+label+'/'+old['k']].append((h,a,z))
                            if b=='rival':
                                pairs['rival/'+method+'/'+label+'/'+old['k']].append((h,a,z))
                learn=right['arms']['learned'+suffix][n]
                for m in ('restore','sham','identity'):
                    v=right['arms'][m+suffix][n]
                    s.ensure(all(v[k]==learn[k] for k in ('q','hits','head','prediction','feature')),'replay')
                if old['k'] not in s.NAMES[:2]:
                    pairs['cut-to-revised/'+label].append((h,hits('cut'+suffix,n,right,new),sum(learn['strata']) if learn['ok'] else 0))
    return dict(columns=['comparisons','first_hits','second_hits','wins_second','losses_second','change_by_history'],
                protected=protected,out={k:summarize(v) for k,v in pairs.items()})


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]) if len(sys.argv)>1 else Path('carousel')),sort_keys=True,separators=(',',':')))

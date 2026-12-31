"""Privileged localization only. Never imported by acquisition, selection or transfer."""
import numpy as np
import json
from .records import BUYERS, ROOT, read, canonical, require, commit_once
from .synthesis import STRUCTURES, Workspace,eligible_indices,design,pooled,mass
from .design import pair
from lab.joints import execute


def discrepancies():
    tests = [[3,4]]
    tests.extend([i,2+j,pair(k)] for k in range(5) for i in (0,1) for j in (0,1))
    return tests


def extract():
    ws = Workspace()
    tests = discrepancies()
    probe = design(ws.tokens,tests)
    # This public set separates all candidates in this grammar. No labels to selection.
    bits = np.packbits(probe.T,axis=1)
    require(len({r.tobytes() for r in bits})==len(STRUCTURES),'separation')
    data = json.loads((ROOT/'learning.json').read_bytes())
    rows = []
    for b in BUYERS:
        tapes = read('tapes-'+b)
        pilot = read('fit-'+b)
        trials = read('learned-'+b)
        scores = read('grade-learned-'+b)
        for (g,k),t in tapes.items():
            x,y = t['data']['x'],t['data']['y']
            prior = mass(data[g-340200]['priors']['late'])
            z = design(ws.tokens,x)
            true = pilot[g,k]['arms']['oracle']['16']
            i = STRUCTURES.index((true['shift'],tuple(true['masks'])))
            for size in (16,32):
                f = trials[g,k]['arms']['live'][str(size)]
                q = f['info']
                j = q['index']
                shortlist = eligible_indices(q['pair'],'live')
                post = pooled(z[:size],y[:size],prior).sum(axis=1)
                require(j in shortlist and abs(post[j]-q['p_selected'])<1e-11,'selection')
                matches = np.all(z[:size]==z[:size,i,None],axis=0)
                diffs = np.flatnonzero(z[:,j]!=z[:,i])+1
                witness = None
                if i!=j:
                    witness = tests[int(np.flatnonzero(probe[:,i]!=probe[:,j])[0])]
                    require(execute(f['raw'],[witness])[0]!=execute(true['raw'],[witness])[0],
                            'witness')
                a = scores[g,k]['arms']
                for label in ([str(size),'frozen'] if size==16 else [str(size)]):
                    for mode in ('restore','sham'):
                        require(all(a[mode][label][v]==a['live'][label][v]
                                    for v in ('fit_z','z','head','q','long')),'preservation')
                    require(a['restore'][label]['hash']==a['live'][label]['hash'],'restoration')
                cut = int(np.count_nonzero(np.array(a['cut'][str(size)]['z'])!=a['live'][str(size)]['z']))
                rows.append(dict(b=b,g=g,k=k,n=size,truth=i,selected=j,
                       true_shortlisted=bool(i in shortlist),correct=i==j,
                       same_prefix=bool(matches[j]),first=int(diffs[0]) if len(diffs) else 0,
                       distinct_later=bool(np.any(diffs>size)),
                       aliases=int(matches.sum()),shortlist_aliases=int(matches[shortlist].sum()),
                       posterior_true=float(post[i]),posterior_chosen=float(post[j]),
                       posterior_alias_mass=float(post[matches].sum()),
                       higher_probability=int(np.sum(post>post[i]+1e-12)),
                       witness=witness,changed_by_cut=cut))
    summary = {}
    for n in (16,32):
        for k in ('Plain','Reverse','Rewire','Mesh','Stop'):
            a = [v for v in rows if v['n']==n and v['k']==k]
            summary[k+str(n)] = dict(total=len(a),nominated=sum(v['true_shortlisted'] for v in a),
                  matched=sum(v['correct'] for v in a),
                  identical_wrong=sum(v['same_prefix'] and not v['correct'] for v in a),
                  later_separated=sum(v['same_prefix'] and v['distinct_later'] for v in a),
                  ambiguity=sum(v['aliases']>1 for v in a),
                  changed=sum(v['changed_by_cut']>0 for v in a))
    return dict(rows=rows,summary=summary,probes=tests)


if __name__=='__main__':
    out = extract()
    commit_once(ROOT/'ambiguity.json',canonical(out)+b'\n')
    for k,v in out['summary'].items():
        print(k,v)

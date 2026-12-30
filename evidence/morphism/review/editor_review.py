"""Scalar differential for the pointer editor. From evidence/ run with PYTHONPATH=."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import permutations,product
from math import log1p
from pathlib import Path
from random import Random
import json

import numpy as np

from lab import patch_editor as app
from morphism.practice import experience


def require(test,why):
    if not test:
        raise ValueError(why)


def walk(model,w):
    path=[0]
    for c in w:
        path.append(model['graph'][path[-1]][c])
    return path


def truth(model,w):
    return [model['labels'][s] for s in walk(model,w)]


@dataclass
class View:
    model:dict
    touched:set
    cells:dict
    errors:set
    counts:list
    head:list
    off:set


def describe(model,rows,touched=frozenset()):
    cells={}
    wrong=set()
    counts=[[0]*4 for _ in model['graph']]
    for r,(commands,labels) in enumerate(rows):
        for j,(s,color) in enumerate(zip(walk(model,commands),labels,strict=True)):
            cells[r,j]=s
            counts[s][color]+=1
            if model['labels'][s]!=color:
                wrong.add((r,j))
    head=[c.index(max(c)) for c in counts]
    off={(r,j) for (r,j),s in cells.items() if counts[s][rows[r][1][j]]<max(counts[s])}
    return View(model,touched,cells,wrong,counts,head,off)


def score(view,goals):
    ok=tied=0
    for w,y in goals:
        last=walk(view.model,w)[-1]
        choices=view.counts[last]
        tied+=choices.count(max(choices))>1
        ok+=view.head[last]==y[-1]
    return ok/len(goals),bool(tied)


def commands(view,rows,limit):
    # Enumerate in a different order, using full token streams as dictionary keys.
    result={}
    if not view.errors:
        return result
    r,t=min(view.errors)
    g,L=view.model['graph'],view.model['labels']
    for j in range(t):
        s=view.cells[r,j]
        a=rows[r][0][j]
        if (s,a) in view.touched:
            continue
        for v,flag in enumerate(L):
            if flag!=rows[r][1][j+1]:
                continue
            if v!=g[s][a]:
                tok=('edge',s,a,v,'end')
                result.setdefault(tok,(v,t-j-1))
            if len(g)<limit:
                tok=('state',s,a,flag,*g[v],'end')
                result.setdefault(tok,(v,t-j-1))
    return result


def apply(view,tok,rows):
    graph=[row[:] for row in view.model['graph']]
    labels=list(view.model['labels'])
    op,s,a,*rest=tok
    end=rest.pop()
    require(end=='end' and all(type(value) is int for value in (s,a,*rest)),'token fields')
    require(0<=s<len(graph) and 0<=a<4 and (s,a) not in view.touched,'pointer')
    if op=='edge':
        target,=rest
        require(target!=graph[s][a] and 0<=target<len(graph),'redirect legality')
    else:
        require(op=='state' and len(rest)==5 and 0<=rest[0]<4,'copy opcode')
        target=len(graph)
        require(all(0<=v<=target for v in rest[1:]),'copied pointers')
        graph.append(rest[1:])
        labels.append(rest[0])
    graph[s][a]=target
    obj=dict(graph=graph,labels=labels)
    return describe(obj,rows,view.touched|{(s,a)})


def column_features(view,next_view,tok,lag,rows,limit):
    op,u,a=tok[:3]
    g=view.model['graph']
    lamps=view.model['labels']
    old=g[u][a]
    dest=next_view.model['graph'][u][a]
    is_new=op=='state'
    pool=[j for j,s in enumerate(lamps) if (s,*g[j])==tok[3:-1]] if is_new else [dest]
    candidate=pool[0]
    used={(r,j+1) for r,(word,_) in enumerate(rows) for j,b in enumerate(word)
          if a==b and view.cells[r,j]==u}
    different={k for k in view.cells if view.cells[k]!=next_view.cells[k]}
    lost=view.errors
    left=next_view.errors
    saved=lost-left
    new=left-lost
    off=next_view.off
    def shrink(x):
        return log1p(x)/4
    def size(points):
        return shrink(len(points))
    def frac(points):
        return len({word for word,_ in points})/len(rows)
    def visits(v):
        return sum(view.counts[v])
    return [
        is_new,lag/7,lag==0,u==limit-1,dest==limit-1,
        int(u in pool)/len(pool),int(old in pool)/len(pool),
        lamps[old]==lamps[candidate],lamps[u]==lamps[candidate],
        sum(x==y for x,y in zip(g[old],g[candidate]))/4,
        shrink(visits(u)),shrink(sum(map(visits,pool))/len(pool)),shrink(visits(old)),
        shrink(sum(next_view.counts[dest])),size(used),size(used&lost),size(used-lost),
        frac(used),frac(different),size(different),size(lost),size(left),
        size(saved),size(new),len(saved)/(len(lost)+1),not left,
        frac(left),frac(off),size(off),size(left-off),
        size(next_view.touched),len(g)==limit]


def compare_view(view,bank,e,i):
    require(view.model==bank.model(i),'updated graph')
    require({tuple(v) for v in np.argwhere(bank.edited[i])}==view.touched,'spent edges')
    require(e.loss[i]==len(view.errors),'lamp conflicts')
    require([sum(v) for v in view.counts]==e.visits[i,:len(view.counts)].tolist(),'exposures')
    require(view.head==e.head[i,:len(view.head)].tolist(),'D06 head')
    require({tuple(v) for v in np.argwhere(e.errors[i])}==view.errors,'padding or errors')
    require({tuple(v) for v in np.argwhere(e.off_mode[i])}==view.off,'modal ties')
    require(all(e.states[i,key[0],key[1]]==v for key,v in view.cells.items()),'state path')


def stage(parents,bank,tasks,previous,rows,limit,counter,depth):
    expected=[commands(parent,rows,limit) for parent in parents]
    slate=app.expand(bank,tasks,previous)
    actual=[set() for _ in parents]
    counter['stage_'+str(depth)]+=len(slate.parent)
    if not len(slate.parent):
        require(not any(expected),'missing proposal')
        return [],[],slate,None
    post=app.measure(slate.bank,tasks)
    x=app.features(previous,post,slate,bank,tasks)
    children=[]
    streams=[]
    for j,p in enumerate(map(int,slate.parent)):
        view=parents[p]
        tok=tuple(slate.token(j))
        require(tok not in actual[p] and tok in expected[p],'opcode membership')
        actual[p].add(tok)
        v,lag=expected[p][tok]
        require(slate.lag[j]==lag and slate.source[j]==tok[1] and slate.command[j]==tok[2],
                'binding or lag')
        model=apply(view,tok,rows)
        compare_view(model,slate.bank,post,j)
        require(app.checked(view.model,[list(tok)])==model.model,'D03 execution')
        counter[tok[0]]+=1
        if tok[0]=='state':
            donors=[k for k,row in enumerate(view.model['graph'])
                    if (view.model['labels'][k],*row)==tok[3:-1]]
            require(int(slate.destination[j]) in donors,'copy donor')
            counter['pooled']+=int(len(donors)>1)
        else:
            require(int(slate.destination[j])==v,'redirect target')
        expected_x=column_features(view,model,tok,lag,rows,limit)
        require(len(expected_x)==32 and np.allclose(expected_x,x[j],rtol=0,atol=1.e-7),'features')
        children.append(model)
        streams.append(tok)
    require(all(set(want)==seen for want,seen in zip(expected,actual)),'missing token')
    return children,streams,slate,post


def scalar(base,rows,goals,counts):
    limit=len(base['graph'])+1
    root=describe(base,rows)
    tasks=app.Tasks.pack(rows)
    bank=app.Programs.start(base)
    evidence=app.measure(bank,tasks)
    compare_view(root,bank,evidence,0)
    parents,tokens,slate,post=stage([root],bank,tasks,evidence,rows,limit,counts,1)
    output,stats=app.examples(base,rows,goals)
    q,tie=score(root,goals)
    counts['examples']+=1
    if not parents:
        require(output is None and stats==dict(first=0,second=0,initial=q),'empty slate')
        counts['empty']+=1
        return {}
    choices,ops,next_slate,_=stage(parents,slate.bank,tasks,post,rows,limit,counts,2)
    require(stats==dict(first=len(parents),second=len(choices),initial=q),'proposal count')
    options=[[] for _ in parents]
    for i,p in enumerate(map(int,next_slate.parent)):
        require(app.checked(base,[list(tokens[p]),list(ops[i])])==choices[i].model,'D03 chain')
        options[p].append(choices[i])
    features,values=output
    result={}
    for i,parent in enumerate(parents):
        reward,amb=score(parent,goals)
        errors=min([len(x.errors) for x in options[i]]+[len(parent.errors)])
        best=[x for x in options[i] if len(x.errors)==errors<len(parent.errors)]
        if not best and any(len(x.errors)==errors for x in options[i]):
            counts['no_op_ties']+=1
        further=[score(x,goals) for x in best] if best else [(reward,amb)]
        second=sum(v for v,t in further)/len(further)
        if best:
            counts['further_improving']+=1
            counts['further_ties']+=int(len(best)>1)
            counts['different_tied_returns']+=int(len({v for v,t in further})>1)
        pair=reward-q,second-q
        require(np.allclose(values[i],pair,rtol=0,atol=1.e-7),'return after refit')
        f=column_features(root,parent,tokens[i],int(slate.lag[i]),rows,limit)
        require(np.allclose(features[i],f,rtol=0,atol=1.e-7),'training feature')
        result[tokens[i]]=(features[i],values[i],tie or amb or any(t for v,t in further))
    return result


def fixture(graph,labels,truth_graph,paid,goals):
    system=dict(graph=truth_graph,labels=labels)
    def traces(batch):
        return [(list(w),truth(system,w)) for w in batch]
    return dict(graph=graph,labels=labels),traces(paid),traces(goals)


def exhaustive():
    counts=Counter()
    # All pairs of two-state, two-command tables. Extra commands stay at reset.
    graphs=[[[a,b,0,0],[c,d,0,0]] for a,b,c,d in product(range(2),repeat=4)]
    paid=[(0,),(1,),*product(range(2),repeat=2)]
    goals=[(),(1,),*product(range(2),repeat=3)]
    for graph,hidden,colors in product(graphs,graphs,product(range(2),repeat=2)):
        scalar(*fixture(graph,list(colors),hidden,paid,goals),counts)
    return counts



def rename(trial,states,letters,colors):
    base,rows,goals=trial
    table=[[0]*4 for _ in states]
    labels=[0]*len(states)
    for i,j in enumerate(states):
        labels[j]=colors[base['labels'][i]]
        for a,v in enumerate(base['graph'][i]):
            table[j][letters[a]]=states[v]
    def convert(batch):
        return [([letters[z] for z in w],[colors[t] for t in y]) for w,y in batch]
    return dict(graph=table,labels=labels),convert(rows),convert(goals)


def redirect(tok,states,letters,colors):
    op,s,a=tok[:3]
    if op=='edge':
        return (op,states[s],letters[a],states[tok[3]],'end')
    row=[None]*4
    for c,v in enumerate(tok[4:8]):
        row[letters[c]]=states[v]
    return (op,states[s],letters[a],colors[tok[3]],*row,'end')


def relabeled_score(view,goals,colors):
    # D06 tie breaking is applied *after* relabeling. This includes unseen
    # states where all counts are zero and every class is tied.
    total=0
    for w,y in goals:
        votes=view.counts[walk(view.model,w)[-1]]
        most=max(votes)
        answer=min(colors[j] for j,x in enumerate(votes) if x==most)
        total+=int(answer==colors[y[-1]])
    return total/len(goals)


def returns(trial,colors):
    base,rows,goals=trial
    root=describe(base,rows)
    limit=len(base['graph'])+1
    prev=relabeled_score(root,goals,colors)
    out={}
    for tok in commands(root,rows,limit):
        child=apply(root,tok,rows)
        options=[apply(child,z,rows) for z in commands(child,rows,limit)]
        improving=[z for z in options if len(z.errors)<len(child.errors)]
        best=min([len(child.errors)]+[len(z.errors) for z in improving])
        successors=[z for z in improving if len(z.errors)==best] or [child]
        final=sum(relabeled_score(z,goals,colors) for z in successors)/len(successors)
        out[tok]=relabeled_score(child,goals,colors)-prev,final-prev
    return out


def actions(trial):
    base,rows,goals=trial
    root=app.Programs.start(base)
    task=app.Tasks.pack(rows)
    before=app.measure(root,task)
    initial=app.expand(root,task,before)
    payload,stats=app.examples(base,rows,goals)
    if payload is None:
        return {}
    x,y=payload
    return {tuple(initial.token(j)):(x[j],y[j]) for j in range(stats['first'])}


def permuted(trial,variants,counts):
    origin=actions(trial)
    identity=tuple(range(4))
    targets={}
    for p,q,s in variants:
        if s not in targets:
            targets[s]=returns(trial,s)
        outcome=actions(rename(trial,p,q,s))
        align={redirect(tok,p,q,s):tok for tok in origin}
        require(set(outcome)==set(align),'renamed candidate set')
        counts['renamings']+=1
        for renamed,(vec,value) in outcome.items():
            token=align[renamed]
            before,old=origin[token]
            require(np.array_equal(vec,before),'renamed features')
            require(np.allclose(targets[s][token],value,rtol=0,atol=1.e-7),'class-tie payoff')
            different=not np.allclose(old,value,rtol=0,atol=1.e-7)
            require(not different or s!=identity,'unexpected renaming effect')
            counts['matched_actions']+=1
            counts['D06_changed_credit']+=int(different)
        if not outcome:
            continue
        order=list(map(align.get,outcome))
        best=max(slot[1] for slot in targets[s].values())
        winners=[tok for tok in origin if targets[s][tok][1]==best]
        first=next(t for t in order if t in winners)
        if len(winners)>1:
            counts['delayed_max_ties']+=1
            changed=first!=winners[0]
            counts['first_destination_changed']+=int(changed)
            counts['different_first_same_features']+=int(changed and
                    np.array_equal(origin[first][0],origin[winners[0]][0]))


def special():
    paid=[(0,),(1,),(2,),(0,0),(2,1),(0,1),(0,1,0)]
    goals=list(product(range(3),repeat=2))
    duplicate=[[0,1,2,0] for _ in range(3)]
    equal=fixture(duplicate,[0,1,1],[[1,1,2,0],*duplicate[1:]],
                  [(0,),(1,),(2,)],[(0,)])
    return [fixture([[0,1,2,0] for _ in range(3)],[0,1,1],
                    [[1,0,2,0],[0,1,2,0],end],paid,goals)
            for end in ([0,1,2,0],[0,0,2,1])]+[equal]


def inspect_goals(trial,counts):
    base,rows,goals=trial
    changed_prefix=[(w,[(i+1)%4 for i in y[:-1]]+[y[-1]]) for w,y in goals]
    changed_last=[(w,[*y[:-1],(y[-1]+1)%4]) for w,y in goals]
    origin=actions(trial)
    first=actions((base,rows,changed_prefix))
    last=actions((base,rows,changed_last))
    require(origin.keys()==first.keys()==last.keys(),'utility can alter slate')
    for tok,(feat,credit) in origin.items():
        require(np.array_equal(first[tok][0],feat) and np.array_equal(last[tok][0],feat),
                'goal leakage into features')
        require(np.array_equal(first[tok][1],credit),'nonterminal utility labels')
        counts['goal_perturbations']+=1
        counts['changed_return']+=int(not np.array_equal(last[tok][1],credit))


def check_all():
    report=dict(exhaustive=exhaustive(),practice=Counter(),permutations=[],leakage=Counter())
    for trial in special():
        c=Counter()
        scalar(*trial,c)
        orbit=product(((0,1,2),(0,2,1)),permutations(range(4)),permutations(range(4)))
        permuted(trial,orbit,c)
        inspect_goals(trial,report['leakage'])
        report['permutations'].append(c)
    rng=Random(892471)
    for i in range(16):
        trial=experience(i%8,i)
        base=trial[0]
        total=len(base['graph'])
        c=report['practice']
        scalar(*trial,c)
        variants=[((0,*rng.sample(range(1,total),total-1)),
                   tuple(rng.sample(range(4),4)),tuple(rng.sample(range(4),4)))
                  for _ in range(4)]
        permuted(trial,variants,c)
        inspect_goals(trial,report['leakage'])
    report['sources']={name:sha256(Path(name).read_bytes()).hexdigest() for name in
                       ('lab/patch_editor.py','lab/propose.py','morphism/practice.py')}
    return report


if __name__=='__main__':
    print(json.dumps(check_all(),sort_keys=True))

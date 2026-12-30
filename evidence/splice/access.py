"""Reachability certificates when every state has its own observed name."""
from collections import deque
from lab.graph import check
from .inverse import validate


def observed_paths(table,states,alphabet):
    check(len(table)==validate(states,alphabet,True) and
          all(type(x) is int and 0<=x<states for x in table))
    paths={0:[]}
    queue=deque([0])
    while queue:
        s=queue.popleft()
        for event in range(alphabet):
            v=table[s*alphabet+event]
            if v not in paths:
                paths[v]=paths[s]+[event]
                queue.append(v)
    return paths


def equivalent_count(table,states,alphabet,memory=True):
    check(len(table)==validate(states,alphabet,memory) and
          all(type(x) is int and 0<=x<states for x in table))
    if not memory:
        return 1
    rows=observed_paths(table,states,alphabet)
    return states**((states-len(rows))*alphabet)


def separator(belief):
    # A different behavior must differ on the first step after
    # some prefix taking the representative to a reachable state.
    if not belief.count():
        raise ValueError('no agreeing program')
    tab,p=belief.export()
    a=belief.alphabet
    s=belief.states
    n=equivalent_count(tab,s,a,belief.memory)
    check(n<=belief.count())
    if n==belief.count():
        return None
    paths=observed_paths(tab,s,a) if belief.memory else {0:[]}
    space=belief.space
    for state,prefix in paths.items():
        for event in range(a):
            argument=a*state+event
            groups=space.separate(belief.root,argument)
            for i,group in enumerate(groups):
                if i!=tab[argument] and group:
                    # Every shorter reachable entry has already been
                    # checked. Its value agrees in every surviving table.
                    word=prefix+[event]
                    second=space.pick(group)
                    from .inverse import build
                    check(p.run(word)[-1]!=build(second,s,a,belief.memory).run(word)[-1])
                    return word,tab,second
    raise AssertionError('inconsistent behavioral mass')


def reconstruct(states,alphabet,ask):
    """Fit an arbitrary reachable operator using one terminal reading per edge."""
    validate(states,alphabet,True)
    table=[0]*(states*alphabet)
    paths={0:[]}
    queue=deque([0])
    rows=[]
    while queue:
        s=queue.popleft()
        for k in range(alphabet):
            w=paths[s]+[k]
            y=ask(w)
            check(type(y) is int and 0<=y<states)
            rows.append([w,y])
            table[s*alphabet+k]=y
            if y not in paths:
                paths[y]=w
                queue.append(y)
    return table,rows

"""All-nonempty-input feasibility under a fixed homomorphism to the base table."""
from collections import Counter, defaultdict
import json
if __package__:
    from . import split_check as audit
else:
    import split_check as audit

A = audit.A


def quotient(hidden,decoder):
    """Moore equivalence on all suffixes, including the empty suffix."""
    color = list(decoder)
    while True:
        ids, updated = {},[]
        for i,y in enumerate(decoder):
            key = (y,*(color[hidden[A*i+x]] for x in range(A)))
            updated.append(ids.setdefault(key,len(ids)))
        if updated == color:
            return color
        color = updated


def reachable(left,right):
    """Every pair reachable from reset by at least one event."""
    seen = set()
    frontier = [(left[x],right[x]) for x in range(A)]
    while frontier:
        i,j = frontier.pop()
        if (i,j) in seen:
            continue
        seen.add((i,j))
        frontier.extend((left[A*i+x],right[A*j+x]) for x in range(A))
    return seen


def endpoint(op,w):
    s = 0
    for x in w:
        s = op[A*s+x]
    return s


def labels(op,paid):
    ballot = defaultdict(list)
    for w,y in paid:
        ballot[endpoint(op,w)].append(y)
    fallback = int(2*sum(y for _,y in paid)>len(paid))
    return [int(2*sum(ballot[i])>len(ballot[i])) if ballot[i] else fallback
            for i in range(len(op)//A)]


def minimum(base,hidden,decoder,paid):
    color = quotient(hidden,decoder)
    representatives = [color.index(i) for i in range(max(color)+1)]
    fibers = [set() for _ in range(len(base)//A)]
    for i,j in reachable(base,hidden):
        fibers[i].add(color[j])
    successors = [tuple(color[hidden[A*i+x]] for x in range(A)) for i in representatives]
    # The initial readout is never charged. Only positive continuations
    # need to agree between reset and a nonempty occurrence at base zero.
    initial = successors[color[0]]
    reusable = [j for j in sorted(fibers[0]) if successors[j]==initial]
    reset = (0,reusable[0] if reusable else -1)
    pairs = [(i,j) for i,classes in enumerate(fibers) for j in sorted(classes)]
    nodes = [reset]+[pair for pair in pairs if pair!=reset]
    moves,output = [],[]
    for i,c in nodes:
        h = color[0] if c<0 else c
        output.append(decoder[representatives[h]])
        for x in range(A):
            target = (base[A*i+x],successors[h][x])
            moves.append(nodes.index(target))
    size = Counter(i for i,c in nodes)
    audit.need(len(size)==len(fibers),"reachable base")
    audit.need(len(nodes)<=len(fibers)*len(representatives),"product limit")
    product = reachable(moves,hidden)
    audit.need({nodes[i] for i,j in product}==set(pairs),"nonempty fibers")
    audit.need(all(output[i]==decoder[j] and nodes[i][1]==color[j] for i,j in product),
               "constructed machine behavior")
    audit.need(all(nodes[v][0]==base[A*nodes[i//A][0]+i%A] for i,v in enumerate(moves)),
               "base projection")
    early,late = [labels(moves,paid[:n]) for n in (16,32)]
    prior = labels(base,paid[:16])
    exact16 = all(early[i]==decoder[j] for i,j in product)
    exact32 = all(late[i]==decoder[j] for i,j in product)
    preserve = all(early[i]==prior[nodes[i][0]] for i,j in product)
    width = max(size.values())
    # Verify the necessary visit conditions without evaluating the witness head.
    seen = [[(endpoint(base,w),color[endpoint(hidden,w)]) for w,y in paid[:n]]
            for n in (16,32)]
    fall = audit.defaults(paid)
    for j,match in enumerate((exact16,exact32)):
        test = all(z in seen[j] or decoder[representatives[z[1]]]==fall[j] for z in pairs)
        audit.need(test==match,"class coverage condition")
    audit.need(preserve==all((decoder[representatives[c]] if (i,c) in seen[0] else fall[0])
                             ==prior[i] for i,c in pairs),"preservation condition")
    return dict(states=len(nodes),width=width,reset_only=not bool(reusable),
                constant=len({decoder[j] for i,j in product})==1,
                exact16=exact16,exact32=exact32,preserve=preserve)


def main():
    cases = json.loads((audit.ROOT/"projected.json").read_bytes())
    summary = {k:Counter() for k in (*audit.LAWS,"all")}
    details = []
    for case in cases:
        law,index = case["law"],case["index"]
        paid,_,_,hidden,bits = audit.source(law,index)
        need = minimum(audit.table(case,0),hidden,bits,paid)
        details.append([law,index,need])
        binary = need["width"] <= 2
        for k in (law,"all"):
            summary[k].update(cases=1,constant=int(need["constant"]),
                              reset_only=int(need["reset_only"]),
                              binary=int(binary),binary16=int(binary and need["exact16"]),
                              binary32=int(binary and need["exact32"]),
                              binary_preserve32=int(binary and need["exact32"] and need["preserve"]),
                              many16=int(need["exact16"]),many32=int(need["exact32"]),
                              many_preserve32=int(need["exact32"] and need["preserve"]))
            summary[k].update(["minimum_"+str(need["states"]),"copies_"+str(need["width"])])
    return dict(summary=summary,digest=audit.fingerprint(details))


if __name__ == "__main__":
    print(json.dumps(main(),indent=2,sort_keys=True))

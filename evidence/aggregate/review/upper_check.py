"""Independent post hoc replay of every one-term edit. Never a buyer."""
from collections import Counter
from pathlib import Path
import json
import sys
import numpy as np
from aggregate.review import panel as p
from aggregate.review import indicator_check as exact
from lab.graph import Program
from lab.integer_batch import run as execute


def collisions(features,targets):
    codes = features.astype(np.int64)@(1<<np.arange(features.shape[1]))
    bins,bucket = np.unique(codes,return_inverse=True)
    votes = np.zeros((len(bins),9),dtype=int)
    np.add.at(votes,(bucket,targets),1)
    return dict(cells=len(bins),forced=int(len(codes)-votes.max(axis=1).sum()))


def scores(x,y,test,answers,ids,flip):
    """Use dense 17 by 17 constrained systems. Keep the packing order."""
    grid = np.full((16,x.shape[1]),-1,dtype=np.int16)
    for pos in range(16):
        eligible = np.ones(x.shape[1],bool)
        eligible[ids] = False
        eligible[ids[pos]] = True
        col = np.flatnonzero(eligible)
        terms = np.tile(ids,(len(col),1))
        terms[:,pos] = col
        values = x.T[terms]
        system = np.ones((len(col),17,17))
        system[:,:16,:16] = values@values.swapaxes(1,2)+np.eye(16)
        system[:,-1,-1] = 0
        rhs = np.full((len(col),17,1),8.)
        rhs[:,:16,0] = values@y
        weight = np.linalg.solve(system,rhs)[:,:,0]
        updated = weight[:,pos].copy()
        weight[:,pos] = 0
        total = weight[:,:16]@test[:,ids].T + test[:,col].T*updated[:,None]
        guessed = p.rounded(total,flip)
        grid[pos,col] = (guessed==answers).sum(axis=1)
    return grid


def deployed(ids,paid,questions,y,flip,x,goal):
    """Check serialized D01 semantics and the exact rational ridge decision."""
    terms = tuple(p.DICTIONARY[j] for j in ids)
    raw = exact.body(terms)
    stamp = p.digest(raw.encode())
    p.check(p.compile_digest(terms)==(stamp,len(raw.encode())),"independent serialization")
    vm = Program.load(raw)
    for inputs,features in ((paid,x),(questions,goal)):
        output = execute(vm,np.array(inputs))[:,-1]
        expected = features[:,ids].astype(np.int64)@(1<<np.arange(16))
        p.check(np.array_equal(output,expected),"packed D01 bits")
    weight = exact.exact_ridge(x[:,ids].astype(int).tolist(),y.tolist())
    prediction = exact.infer_exact(goal[:,ids].astype(int).tolist(),weight,flip)
    return stamp,np.asarray(prediction),weight


def one(root,g,k):
    name = str(g)+"-"+k
    rows = p.load(root/"obs"/(name+"-integrated.json"))[0]["rows"]
    selected = p.load(root/"transfer"/(name+"-live.json"))[0]
    p.check(p.digest(p.encoded(rows))==selected["paid"],"paid commitment")
    artifact = selected["16"]
    ids = [p.INDEX[tuple(term)] for term in artifact["terms"]]
    p.check(len(set(ids))==len(ids)==16,"incumbent")
    truth,flip = p.systems(g)[k]
    paid = [w for w,v in rows]
    questions = p.words(817121+g,256,8)
    actual = np.array([p.physical(truth,w) for w in paid])
    answers = np.array([p.physical(truth,w) for w in questions])
    p.check(np.array_equal(actual,p.natural(rows)) and rows[0][1]==8*flip,"true counts")
    if flip:
        answers = 8-answers
    x,goal = p.atoms(paid),p.atoms(questions)
    row = collisions(goal[:,ids],answers)
    for n in (16,32):
        stamp,pred,w = deployed(ids,paid[:n],questions,actual[:n],flip,x[:n],goal)
        grade = artifact["score"][str(n)]
        p.check(stamp==artifact["raw"] and grade["flip"]==flip,"graph identity")
        p.check(np.max(abs(np.array(w,dtype=float)-grade["head"]))<1e-9,"head")
        original = int(np.sum(pred==answers))
        p.check(original==grade["hits"] and p.mark(answers,pred)["predictions"]==grade["predictions"],
                "incumbent score")
        a = scores(x[:n],actual[:n],goal,answers,ids,flip)
        p.check((a[np.arange(16),ids]==original).all(),"unchanged choices")
        best = int(a.max())
        winners = np.argwhere(a==best)
        first = None
        for slot,j in winners:
            winner = ids.copy()
            winner[slot] = j
            stamp,replay,_ = deployed(winner,paid[:n],questions,actual[:n],flip,x[:n],goal)
            p.check(int(np.sum(replay==answers))==best,"exact winner")
            if first is None:
                first = dict(position=int(slot),predicate=int(j),verified=stamp)
        row[str(n)] = dict(first,original=original,hits=best,ties=len(winners),
                           better=int((a>original).sum()),population=int((a>=0).sum()),
                           digest=p.digest(a.astype("<i2").tobytes()))
    return row


def run(root):
    reconstructed,statistics = {},{}
    for k in ("select","store"):
        group = Counter()
        for g in range(16):
            key = f"{g}-{k}"
            record = one(root,g,k)
            reconstructed[key] = record
            if (root/"upper"/(key+".json")).exists():
                value,duration = p.load(root/"upper"/(key+".json"))
                p.check(value==record and duration>0,"unit record "+key)
            for metric in ("cells","forced"):
                group[metric] += record[metric]
            for n in ("16","32"):
                item = record[n]
                p.check(item["population"]==16*(2652-15),"wrong population")
                for metric in ("population","ties","original","hits","better"):
                    group[n+"_"+metric] += item[metric]
                group[n+"_improved"] += int(item["hits"]>item["original"])
                group[n+"_multiple"] += int(item["ties"]>1)
        statistics[k] = group
    payload = p.encoded(reconstructed)
    p.check(payload+b"\n"==Path("aggregate/upper.json").read_bytes(),"merged summary")
    return dict(summary=statistics,payload=p.digest(payload),dense_solves=64*16*(2652-15),
                distinct_lists_per_unit=1+16*(2652-16))


if __name__=="__main__":
    print(p.encoded(run(Path(sys.argv[1]))).decode())

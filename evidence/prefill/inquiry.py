"""Public acquisition and accounting. A reset returns only its terminal rating."""
from random import Random
import numpy as np
from lab.prefill import probe,check
from work.route import canonical,digest
from rollup.practice import now,since
from .review.structured import schedule,active

BUYERS = ('fixed','cluster','information')


def charges(x):
    tokens = sum(len(q) for q in x)
    ratings = sum(t<154 for q in x for t in q)
    buttons = sum(t>=7 for q in x for t in q)
    return dict(tokens=tokens,ratings=ratings,buttons=buttons,defaults=tokens-ratings,
                breaks=tokens-buttons-len(x),resets=len(x),replies=len(x))


class Port:
    def __init__(self,ask):
        self.ask = ask
        self.x,self.y,self.events = [],[],[]

    def buy(self,w):
        self.events.append(digest(canonical([self.x,self.y,w])))
        reply = self.ask(w.copy())
        self.x.append(w.copy())
        self.y.append(reply)
        return reply

    def tape(self):
        check(len(self.x)==len(self.y)==32)
        return dict(x=self.x,y=self.y,events=self.events,bill=charges(self.x))


def questions(n):
    r = Random(16696350+n)
    words = []
    for _ in range(1 if n==2 else 16):
        order = list(range(21))
        r.shuffle(order)
        for b in order:
            amounts = [2,4,6] if b%7==5 else [1,2,4]
            words.append(probe(list(zip(r.sample(range(21),3),amounts)),b))
    return words[:6] if n==2 else words


def select(z,weight,words,size):
    check(z.shape==(len(weight),len(words)) and (z>=0).all() and (z<=6).all())
    check(min(weight)>=0 and abs(sum(weight)-1)<1.e-6)
    w = np.array(weight,dtype=np.float64)
    active_words = np.ones(len(words),dtype=bool)
    picks,history = [],[]
    code = np.zeros(len(w),dtype=np.int64)
    ix = np.arange(len(words))[:,None]
    for _ in range(size):
        _,group = np.unique(code,return_inverse=True)
        labels = 7*group + z.T
        # Joint entropy can be evaluated by a lookup at each sample's
        # own bucket. This avoids materializing the response product.
        height = int(labels.max())+1
        index = ix*height+labels
        mass = np.bincount(index.ravel(),weights=np.tile(w,len(words)))
        log = np.log(np.maximum(mass[index],1.e-300))
        score = -(log*w).sum(1)
        score[~active_words] = -1.
        j = int(score.argmax())
        picks.append(j)
        history.append(dict(entropy=float(score[j]),scores=digest(score.astype('<f8').tobytes())))
        active_words &= np.array([v!=words[j] for v in words])
        code = 7*code+z[:,j]
    return picks,history


def acquire(ask,buyer):
    check(buyer in BUYERS)
    p = Port(ask)
    records,bill = [],{}
    start = now()
    if buyer=='fixed':
        for w in schedule():
            p.buy(w)
    elif buyer=='cluster':
        x,y,records = active(p.buy)
        check(x==p.x and y==p.y)
    else:
        from .review.prior import bank,predict
        for w in [[1],[1,12]]+questions(2):
            p.buy(w)
        for n in (8,12,16,24):
            check(len(p.x)==n)
            t = now()
            members,s = bank(p.x,p.y)
            fit = since(t)
            t = now()
            offers = questions(n)
            z = predict(members,s['flags'],offers)
            order,details = select(z,s['weights'],offers,4 if n<16 else 8)
            record = dict(prefix=digest(canonical([p.x,p.y])),n=n,sample=s,
                         proposals=digest(canonical(offers)),forecast=digest(z.astype('i1').tobytes()),
                         choices=order,details=details)
            records.append(record)
            bill[str(n)] = dict(fit=fit,rank=since(t))
            for j in order:
                p.buy(offers[j])
    tape = p.tape()
    tape['decisions'] = records
    bill['acquire'] = since(start)
    return tape,bill

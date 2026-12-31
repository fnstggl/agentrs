"""Only offers, purchases and bills cross the public boundary."""
def validate(word,n=8):
    if type(word) is not list or len(word)>n or any(type(t) is not int or not 0<=t<20 for t in word):
        raise ValueError('offer')


def check(x,y):
    if not (type(x) is list and type(y) is list and len(x)==len(y) and
            len(x) in (16,32) and x[0]==[] and all(type(v) is int and v in (0,1) for v in y)):
        raise ValueError('purchases')
    for w in x:
        validate(w)


def costs(x):
    m,n=sum(map(len,x)),len(x)
    return dict(offers=m,fields=2*m,resets=n,requests=n,actions=m+2*n)

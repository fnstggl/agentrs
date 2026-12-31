"""Observable evidence for each late decision. Never call a simulator here."""


def inputs(t,mode):
    x,y = t['x'],t['y']
    if mode=='early':
        return x[:16],y[:16]
    if mode=='neutral':
        return t['nx'],t['ny']
    if mode=='repeat':
        return x[:16]*2,y[:16]*2
    if mode=='old':
        return x[:24]+x[8:16],y[:24]+y[8:16]
    if mode=='mutate':
        return x,y[:24]+[1-v for v in y[24:]]
    if mode not in ('frozen','suppress','revise','rebuild','pooled','challenge','restore'):
        raise ValueError(mode)
    return x,y

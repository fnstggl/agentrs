"""Post-hoc contrasts excluding the unassisted eight-label prediction."""
from audit_credit import *


def extra(data):
    L={k:np.array([[r[k]['loss'] for r in h['rows']] for h in data]) for k in ARMS}
    idx=np.random.default_rng(6571).integers(20,size=(10000,20))
    def gain(k,v):
        d=(L[k]-L[v])[:,:,1:].mean((1,2))
        return [float(d.mean()),*np.quantile(d[idx].mean(1),[.025,.975]).tolist()]
    out={k:float(v[:,:,1:].mean()) for k,v in L.items()}
    return dict(after_first=out,over_original=gain('original','learned'),
                inference=gain('original','same'),choice=gain('same','learned'),
                over_heavy=gain('heavy','learned'))


if __name__=='__main__':
    print(json.dumps(extra(records()),indent=1,allow_nan=False))

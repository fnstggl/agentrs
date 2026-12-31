"""Numerical sensitivity on the original non-joint contexts, without making purchases."""
from collections import Counter
import json
if __package__:
    from . import ask_read as a
else:
    import ask_read as a

np = a.np
r = a.r


def sensitivity(m):
    stats = Counter()
    for i,row in enumerate(a.src.read('tapes-'+m)):
        if i%5==0:
            _,(params,selector,actor) = a.models(i//5,m)
        x = np.array([row['x']],np.int16)
        y = np.array([row['y']],np.int8)
        for n in range(6,32):
            xx,yy = x[:,:n],y[:,:n]
            bank,first = r.variants(r.frozen(params,xx,yy))
            mask = first==np.arange(72)
            z = r.simulate(bank,xx)
            h,l = r.byte_calibration(z,yy)
            idx = np.nonzero(abs(h[0,:,1])<1.e-12)[0]
            stats['contexts'] += 1
            stats['near_zero_eligible'] += int(mask[0,idx].sum())
            if not len(idx):
                continue
            msg = row['orders'][n]['message']
            a.check(msg['detail']['bank']==a.sha(bank.tobytes()),'near-zero bank')
            stats['near_zero_contexts'] += 1
            for j in idx:
                exact = r.exact_sign(z[0,j],yy[0])
                val = h[0,j,1]
                if mask[0,j]:
                    stats['exact_zero'] += int(exact==0)
                    stats['negative_at_exact_zero'] += int(exact==0 and val<0)
                    stats['strict_wrong_sign'] += int(exact!=0 and (val<0)!=(exact<0))
                h[0,j,1] = abs(val)*exact
            feat = r.fields(bank,mask,xx,yy,z,h,l)
            scores = a.network(selector,feat,True)
            which = int(np.where(mask[0],scores,-np.inf).argmax())
            menu = a.MENU[(n-2)%8]
            features,p,variance = a.describe(xx[0],yy[0],menu,bank,mask,h,scores,which)
            values = variance if m=='variance' else a.network(actor,features[None])
            stats['changed_rank_scores'] += int(a.sha(scores.tobytes())!=msg['detail']['ranking'])
            stats['changed_edit'] += int(which!=msg['detail']['edit'])
            stats['changed_choice'] += int(values.argmax()!=msg['offer'])
            stats['changed_forecast_1e-10'] += int(np.max(abs(p[msg['offer']]-msg['prediction']))>1.e-10)
    return stats


if __name__=='__main__':
    print(json.dumps({m:sensitivity(m) for m in a.POLICIES if m!='joint'},sort_keys=True))

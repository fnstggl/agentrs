"""(a) univariate: does each learner-visible property of a CONSISTENT program predict being right on the test input?
Pooled AUC (family-clustered CI) and WITHIN-INSTANCE AUC (pairs of a right and a wrong consistent program of the same
instance: the selection-relevant ranking)."""
import json, sys
from collections import Counter
sys.path.insert(0, '.')
from common_hp import load, auc, within_auc, within_auc_parts, boot_ratio, boot_auc_pooled

rows, inst, cons = load()
cons = [c for c in cons if c.get('run_ok', True)]
FEATS = ["lines", "chars", "int_literals", "big_literals", "branches", "loops", "funcs", "uses_len", "cmp_const",
         "dim_literals", "grid_literal", "colour_literals", "repair", "na3", "agree_prior", "n_ans_prior",
         "agree_all", "share_all", "n_eq_ex", "n_eq_test", "eq_break", "eq_gain", "ceq_ex", "ceq_test", "ceq_break",
         "err_frac_tf", "shape_rel_violated", "novel_colour", "palette_rel_violated", "ncol_out_outside",
         "change_dev", "change_rel_dev", "identity_on_test", "uniform_test", "size_ratio_outside"]
ys = [c['y'] for c in cons]
fams = [c['fam'] for c in cons]
grp = [(c['run'], c['step']) for c in cons]
print("n", len(cons), "pos", sum(ys), "fams", len(set(fams)))
out = {}
for f in FEATS:
    s = [float(c.get(f, 0) or 0) for c in cons]
    a = auc(s, ys)
    wa, npairs = within_auc(s, ys, grp)
    per = within_auc_parts(s, ys, grp, fams)
    pos_mean = sum(x for x, y in zip(s, ys) if y) / max(1, sum(ys))
    neg_mean = sum(x for x, y in zip(s, ys) if not y) / max(1, len(ys) - sum(ys))
    out[f] = dict(auc=round(a, 3), auc_ci=boot_auc_pooled(s, ys, fams, n=400), within=round(wa, 3),
                  within_ci=boot_ratio(per, n=1000), pairs=npairs, fams_with_pairs=len(per),
                  mean_pos=round(pos_mean, 3), mean_neg=round(neg_mean, 3))
    print(f"{f:20s} pooled {a:.3f} {out[f]['auc_ci']}  within {wa:.3f} {out[f]['within_ci']} pairs {npairs} "
          f"mean+ {pos_mean:.3f} mean- {neg_mean:.3f}")
json.dump(out, open('/home/user/agentrs/swm/results/swm3/gen/hypothesis_prior/univariate.json', 'w'), indent=1)

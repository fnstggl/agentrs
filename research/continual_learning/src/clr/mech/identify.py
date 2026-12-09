"""Causal identification vs predictive association for learned parent sets (RES-E, DIRECTIVE Part 5 §15).

A learned parent set P of a mechanism version is the MAP set of a PREDICTIVE conditional p(y_j | x_P) chosen by
Bayesian evidence. It is called a set of CAUSAL parents only under the identification assumptions below; every edge
that fails a check, or that enters through a history/lag column, is labelled "predictive".

Identification assumptions (stated, partly untestable):
  A1 causal sufficiency: no unobserved common cause of y_j and any candidate parent (hidden confounders violate it);
  A2 action exogeneity: the agent's actions are chosen independently of unobserved state (randomised exploration);
  A3 time order: parents are measured at t, the child at t+1 (no instantaneous effects inside a transition);
  A4 faithfulness: conditional independences in the data are those of the causal graph;
  A5 positivity / overlap: the parent configurations used later (planning) were visited;
  A6 the given variables are the causal variables and the observation is Markov of the stated order.
Checks implemented (NECESSARY conditions only; passing them does not prove A1-A6):
  C1 action randomisation (A2): R^2 of a linear regression of each action column on the state columns of the
     version's rows < 0.05;
  C2 residual independence (A1 symptom): under A1 with independent transition noise the residuals of different
     outputs at the same transition are uncorrelated; |corr| significant at Bonferroni-corrected p < 0.01 flags a
     hidden common cause (or a missing parent) for both outputs;
  C3 invariance across environments (ICP-style, Peters et al. 2016 — reference not re-fetched this session): the
     version's residual mean is equal across its activation episodes (one-way ANOVA p >= 0.01);
  C4 no lag/history parent: a parent from the history block marks a predictive proxy for unobserved state.
Label: an edge is "causal|A1-A6" iff C1 (for action edges), C2, C3 and C4 all pass; otherwise "predictive".
"""
from __future__ import annotations

import numpy as np
from scipy import stats as sst


def _rows_version_map(L, j):
    """row -> (vid) for output j from the provenance of non-merged versions."""
    lib = L.libs[L.out[j].lib]
    m = {}
    for v in lib.versions.values():
        if v.status == "merged":
            continue
        for (r, jj, w) in v.prov:
            if jj == j:
                for q in r:
                    m[int(q)] = v.vid
    return m


def _residuals(L, j, rows, vid):
    lib = L.libs[L.out[j].lib]
    v = lib.versions[vid]
    X = L.XA[rows]
    return L.YA[rows, j] - v.stats.mean(L._phi(j, X, v.P))


def identification_report(L, state_cols, action_cols, hist_cols=(), alpha: float = 0.01) -> dict:
    """Per output, per confirmed version: parents (as x columns), check results, edge labels."""
    XA = L.XA
    maps = [_rows_version_map(L, j) for j in range(L.out_dim)]
    out = []
    n_tests = max(1, L.out_dim - 1)
    for j in range(L.out_dim):
        st = L.out[j]
        lib = L.libs[st.lib]
        for v in lib.versions.values():
            if v.status != "confirmed":
                continue
            rows = np.array(sorted(q for q, k in maps[j].items() if k == v.vid), int)
            if len(rows) < 30:
                continue
            cols = [int(st.cols[p]) for p in v.P]
            res_j = _residuals(L, j, rows, v.vid)
            # C1 action randomisation
            S = XA[rows][:, list(state_cols)]
            c1 = {}
            for a in action_cols:
                A = XA[rows, a]
                Z = np.concatenate([S, np.ones((len(S), 1))], 1)
                w, *_ = np.linalg.lstsq(Z, A, rcond=None)
                r2 = 1 - np.var(A - Z @ w) / max(np.var(A), 1e-12)
                c1[int(a)] = float(r2)
            c1_pass = all(r2 < 0.05 for r2 in c1.values())
            # C2 residual independence vs other outputs
            c2 = {}
            for i in range(L.out_dim):
                if i == j:
                    continue
                common = [q for q in rows if q in maps[i]]
                if len(common) < 30:
                    continue
                common = np.array(common, int)
                vi = np.array([maps[i][q] for q in common])
                ri = np.zeros(len(common))
                for k in np.unique(vi):
                    m = vi == k
                    ri[m] = _residuals(L, i, common[m], int(k))
                rj = _residuals(L, j, common, v.vid)
                r, p = sst.pearsonr(rj, ri)
                c2[int(i)] = {"corr": float(r), "p": float(p)}
            c2_pass = all(d["p"] * n_tests >= alpha for d in c2.values())
            # C3 invariance across activation episodes (contiguous runs of rows)
            breaks = np.where(np.diff(rows) > 1)[0] + 1
            segs = [s for s in np.split(np.arange(len(rows)), breaks) if len(s) >= 10]
            if len(segs) >= 2:
                p3 = float(sst.f_oneway(*[res_j[s] for s in segs]).pvalue)
            else:
                p3 = float("nan")
            c3_pass = not (p3 < alpha)
            labels = {}
            for c in cols:
                if c in set(hist_cols):
                    labels[c] = "predictive(history proxy)"
                elif c in set(action_cols):
                    labels[c] = "causal|A1-A6" if (c1_pass and c2_pass and c3_pass) else "predictive"
                else:
                    labels[c] = "causal|A1-A6" if (c2_pass and c3_pass) else "predictive"
            out.append({"output": j, "vid": v.vid, "parents": cols, "n": int(len(rows)),
                        "C1_action_r2": c1, "C1_pass": c1_pass, "C2": c2, "C2_pass": c2_pass,
                        "C3_p": p3, "C3_pass": c3_pass, "labels": {str(k): s for k, s in labels.items()}})
    return {"assumptions": ["A1 causal sufficiency", "A2 action exogeneity", "A3 time order", "A4 faithfulness",
                            "A5 positivity", "A6 correct variables / Markov order"], "versions": out}


def edge_scores(report, true_parents: list, causal_only: bool) -> dict:
    """Precision / recall of learned (or causal-labelled) edges against true parents per output (x columns)."""
    tp = fp = fn = 0
    for j, tp_set in enumerate(true_parents):
        vs = [v for v in report["versions"] if v["output"] == j]
        for v in vs:
            pred = {int(c) for c, lab in v["labels"].items() if (not causal_only or lab.startswith("causal"))}
            tp += len(pred & set(tp_set))
            fp += len(pred - set(tp_set))
            fn += len(set(tp_set) - pred)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1)}

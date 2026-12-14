"""Faster implementations of the fixed-budget comparators.

The greedy selectors return the full selection order, so that native and
matched-budget subsets are prefixes of one run. The arithmetic follows
baselines_q1.py.
"""

import numpy as np
import baselines_q1 as B

_ent = B._ent
_BINS = B._BINS


def _prep(X, y, max_samples, random_state):
    X, y = np.asarray(X, float), np.asarray(y, int)
    Xr, yr = B._sub(X, y, max_samples, random_state)
    y_d = (yr - yr.min()).astype(np.int64)
    D = [B._disc(Xr[:, i]) for i in range(Xr.shape[1])]
    return Xr, yr, y_d, D


# information terms on pre-discretised columns (same operations as baselines_q1)
def _t_ff(a, b):            # _mi_feat_feat
    return max(0.0, _ent(a) + _ent(b) - _ent(a, b))

def _t_joint(a, b, y_d):    # _joint_mi
    ab = a * (_BINS + 1) + b
    return max(0.0, _ent(ab) + _ent(y_d) - _ent(ab, y_d))

def _t_cmi(a, y_d, c):      # _cmi(xi, y, xj)
    b = y_d.astype(np.int64)
    return max(0.0, _ent(a, c) + _ent(b, c) - _ent(c) - _ent(a, b, c))

def _t_cpy(a, b, y_d):      # _cmi_pair_cond_y
    return max(0.0, _ent(a, y_d) + _ent(b, y_d) - _ent(y_d) - _ent(a, b, y_d))

def _mi_xy(D, y_d):
    return np.array([max(0.0, _ent(a) + _ent(y_d) - _ent(a, y_d)) for a in D])


def _greedy(D, y_d, k, kind):
    d = len(D)
    mi_xy = _mi_xy(D, y_d)
    bf = int(np.argmax(mi_xy))
    sel = [bf]
    used = np.zeros(d, bool); used[bf] = True
    T1 = [[] for _ in range(d)]   # per-candidate terms in selection order
    T2 = [[] for _ in range(d)]
    trace = [float(mi_xy[bf])]

    def add_terms(j):
        for i in range(d):
            if used[i]:
                continue
            a, b = D[i], D[j]
            if kind == "mrmr":
                T1[i].append(_t_ff(a, b))
            elif kind == "jmi":
                T1[i].append(_t_joint(a, b, y_d))
            elif kind == "cmim":
                T1[i].append(_t_cmi(a, y_d, b))
            elif kind == "cife":
                T1[i].append(_t_ff(a, b))
                T2[i].append(_t_cpy(a, b, y_d))

    add_terms(bf)
    while len(sel) < k:
        best_J, nxt = -np.inf, -1
        for i in range(d):
            if used[i]:
                continue
            if kind == "mrmr":
                J = mi_xy[i] - float(np.mean(T1[i]))
            elif kind == "jmi":
                J = float(np.mean(T1[i]))
            elif kind == "cmim":
                J = float(min(T1[i]))
            else:
                J = mi_xy[i] - sum(T1[i]) + sum(T2[i])
            if J > best_J:
                best_J, nxt = J, i
        if nxt == -1:
            break
        sel.append(nxt); used[nxt] = True; trace.append(float(best_J))
        if len(sel) < k:
            add_terms(nxt)
    return sel, trace


def greedy_select(kind, X, y, k=None, max_samples=B.MAX_SAMPLES_FS,
                  random_state=B.RANDOM_STATE):
    """Returns (sorted native set, full greedy order, score trace)."""
    Xr, yr, y_d, D = _prep(X, y, max_samples, random_state)
    if k is None:
        k = B._k(len(D))
    order, trace = _greedy(D, y_d, k, kind)
    return sorted(order), order, trace


def rank_select(kind, X, y, k=None, max_samples=B.MAX_SAMPLES_FS,
                random_state=B.RANDOM_STATE, **kw):
    """MI, ReliefF and RF-Imp: score once and order by decreasing score."""
    X, y = np.asarray(X, float), np.asarray(y, int)
    Xr, yr = B._sub(X, y, max_samples, random_state)
    d = Xr.shape[1]
    if kind == "mi":
        y_d = (yr - yr.min()).astype(np.int64)
        s = np.array([B._mi_feat_cls(Xr[:, i], y_d) for i in range(d)])
    elif kind == "relieff":
        s = _relieff_weights(Xr, yr, kw.get("n_neighbors", 10), random_state)
    elif kind == "rfimp":
        from sklearn.ensemble import RandomForestClassifier
        rf = RandomForestClassifier(n_estimators=kw.get("n_estimators", 200),
                                    random_state=random_state, n_jobs=kw.get("n_jobs", 1))
        rf.fit(Xr, yr); s = rf.feature_importances_
    order = [int(i) for i in np.argsort(s)[::-1]]
    if k is None:
        k = B._k(d)
    return sorted(order[:k]), order, [float(s[i]) for i in order]


def _relieff_weights(Xr, yr, n_neighbors, random_state):
    # same computation as baselines_q1.relieff_select up to W /= n
    n, d = Xr.shape
    rng = Xr.max(0) - Xr.min(0); rng[rng < 1e-12] = 1.0
    Xn = (Xr - Xr.min(0)) / rng
    classes = np.unique(yr)
    p_cls = {c: (yr == c).sum() / n for c in classes}
    W = np.zeros(d)
    for i in np.random.RandomState(random_state).permutation(n):
        xi, yi = Xn[i], yr[i]
        same = np.where(yr == yi)[0]; same = same[same != i]
        if len(same) == 0:
            continue
        k_h = min(n_neighbors, len(same))
        hits = same[np.argsort(np.sum((Xn[same] - xi) ** 2, axis=1))[:k_h]]
        W -= np.mean(np.abs(Xn[hits] - xi), axis=0)
        for c in classes:
            if c == yi:
                continue
            other = np.where(yr == c)[0]
            if len(other) == 0:
                continue
            k_m = min(n_neighbors, len(other))
            misses = other[np.argsort(np.sum((Xn[other] - xi) ** 2, axis=1))[:k_m]]
            weight = p_cls[c] / (1.0 - p_cls.get(yi, 0.0) + 1e-12)
            W += weight * np.mean(np.abs(Xn[misses] - xi), axis=0)
    W /= n
    return W
"""Reference implementations of FJMI, FJMIUR and FJMIIV.

FJMI follows Salem et al. (2021), FJMIUR follows Salem et al. (2022a) with
class-by-class instance selection in the multiclass case, and FJMIIV
follows Salem et al. (2022b).
"""

import warnings

import numpy as np
from scipy.spatial.distance import cdist


# Shared configuration

RANDOM_STATE   = 42
OUTER_SPLITS   = 5
INNER_SPLITS   = 3
CALIB_CV       = 3
MAX_SAMPLES_FS = 2500
FJMIIV_P       = 1
_EPS           = 1e-12
warnings.filterwarnings("ignore")
np.random.seed(RANDOM_STATE)


# Fuzzy relations and information measures (Salem et al., 2021)

def rel_lap(x):
    x = np.asarray(x, float).ravel()
    return np.exp(-np.abs(x[:, None] - x[None, :]))

def rel_cls(y):
    y = np.asarray(y).ravel()
    return (y[:, None] == y[None, :]).astype(float)

def H_cs(r):
    n = r.shape[0]
    return -np.sum(np.log2(np.clip(np.sum(r, 0)/n, _EPS, 1.0))) / n

def FMI(a, b):
    return H_cs(a) + H_cs(b) - H_cs(np.minimum(a, b))

def iFMI(a, b, c):
    ab, ac, bc = np.minimum(a,b), np.minimum(a,c), np.minimum(b,c)
    return (H_cs(a)+H_cs(b)+H_cs(c)+H_cs(np.minimum(ab,c))) - \
           (H_cs(ab)+H_cs(ac)+H_cs(bc))

def _sub(X, y, mx, rs):
    """Stratified subsample of at most mx rows."""
    if X.shape[0] <= mx:
        return X, y
    from sklearn.model_selection import train_test_split
    try:
        _, Xs, _, ys = train_test_split(X, y, test_size=mx, stratify=y,
                                        random_state=rs)
        return Xs, ys
    except Exception:
        idx = np.random.RandomState(rs).choice(X.shape[0], mx, replace=False)
        return X[idx], y[idx]                          # single index array for X and y


# FJMI (Salem et al., 2021)

def fjmi_select(X, y, max_samples=MAX_SAMPLES_FS, random_state=RANDOM_STATE, **kw):
    X, y = np.asarray(X, float), np.asarray(y, int)
    d = X.shape[1]
    Xr, yr = _sub(X, y, max_samples, random_state)
    rc = rel_cls(yr)
    bf, mm = 0, 0.0
    for i in range(d):
        v = FMI(rel_lap(Xr[:,i]), rc)
        if v > mm: mm, bf = v, i
    sel, vals, SN = [bf], [mm], rel_lap(Xr[:, bf])
    used = np.zeros(d, bool); used[bf] = True
    for _ in range(1, d):
        mj, nxt, Ics = 0.0, -1, FMI(SN, rc)
        for i in range(d):
            if used[i]: continue
            rx = rel_lap(Xr[:,i])
            J  = FMI(rx, rc) + Ics - iFMI(rx, SN, rc)
            if J > mj: mj, nxt = J, i
        if nxt == -1 or mj <= vals[-1]: break
        sel.append(nxt); vals.append(mj)
        SN = np.minimum(SN, rel_lap(Xr[:, nxt])); used[nxt] = True
    return sorted(sel)


# FJMIUR (Salem et al., 2022a) with class-by-class instance selection

def isur(X, y):
    X, y = np.asarray(X, float), np.asarray(y, int)
    u, c = np.unique(y, return_counts=True); bx = u[np.argmin(c)]
    mm, mx = (y == bx), (y != bx)
    if mm.sum() == 0 or mx.sum() == 0: return X, y
    D = cdist(X[mm], X[mx]).T.copy(); pk = min(mm.sum(), mx.sum())
    si = np.empty(pk, int)
    for i in range(pk):
        b = int(np.argmin(D[:,i])); si[i] = b; D[b,:] = np.inf
    return np.vstack([X[mm], X[mx][si]]), np.concatenate([y[mm], y[mx][si]])

def isur_mc(X, y):
    """Instance selection of FJMIUR (Salem et al., 2022a, Sec. 4.1, Alg. 1).

    k is the size of the minority class (the first label in sorted order if
    tied). For every other class c separately, each minority instance, in
    data order, takes its nearest (Euclidean) not yet selected instance of
    class c. The result contains all minority instances and k instances of
    every other class. With two classes this equals isur().
    """
    X, y = np.asarray(X, float), np.asarray(y, int)
    u, c = np.unique(y, return_counts=True)
    if len(u) < 2: return X, y
    bx = u[np.argmin(c)]; mm = (y == bx); Xm = X[mm]; k = int(mm.sum())
    parts_X, parts_y = [Xm], [y[mm]]
    for cl in u:
        if cl == bx: continue
        Xc = X[y == cl]
        D = cdist(Xm, Xc).T.copy()          # rows: class-c instances, columns: minority instances
        si = np.empty(min(k, Xc.shape[0]), int)
        for i in range(si.shape[0]):
            b = int(np.argmin(D[:, i])); si[i] = b; D[b, :] = np.inf
        parts_X.append(Xc[si]); parts_y.append(np.full(si.shape[0], cl, dtype=y.dtype))
    return np.vstack(parts_X), np.concatenate(parts_y)

def fjmiur_select(X, y, max_samples=MAX_SAMPLES_FS, random_state=RANDOM_STATE, **kw):
    Xi, yi = isur_mc(np.asarray(X, float), np.asarray(y, int))
    if len(np.unique(yi)) < 2: Xi, yi = X, y
    return fjmi_select(Xi, yi, max_samples=max_samples, random_state=random_state)


# FJMIIV (Salem et al., 2022b)

def _normdata(X, y):
    X = np.asarray(X, float).copy(); y = np.asarray(y, int).ravel()
    L, t = int(y.max()), X.shape[1]
    iv = np.zeros((L, t))
    for k in range(1, L+1):
        m = (y == k)
        if m.any(): iv[k-1] = X[m].mean(0)
    am = np.abs(X.min(0)); X += am; iv += am
    mx = X.max(0); mx[mx < _EPS] = 1.0
    return np.clip(X/mx, 0, 1), np.clip(iv/mx, 0, 1)

def _simrel(X, y, p=1):
    Xn, iv = _normdata(X, y)
    m, t, L = Xn.shape[0], Xn.shape[1], iv.shape[0]
    s3 = np.zeros((t, m, L))
    for k in range(L):
        s3[:,:,k] = (1.0 - np.abs(iv[k][None,:]**p - Xn)**p).T
    return np.clip(s3.reshape(t, m*L, order='F').T, 0, 1), iv

def _fh(s):
    s = np.where(s == 0, 1e-10,
                 np.where(s == 1, 1 - 1e-10, np.asarray(s, float)))
    return np.sum(-s*np.log(s) - (1-s)*np.log(1-s))

def _f2(f1, f2, HC):
    return _fh(f1) + HC - _fh(np.minimum(f1, f2))

def _f3(f1, f2, f3, HC, ICX):
    return (ICX + _fh(f2) + _fh(np.minimum(np.minimum(f1,f2), f3))) - \
           (_fh(np.minimum(f1,f2)) + _fh(np.minimum(f2,f3)))

def fjmiiv_select(X, y, p=FJMIIV_P, max_samples=MAX_SAMPLES_FS,
                  random_state=RANDOM_STATE, **kw):
    X, y = np.asarray(X, float), np.asarray(y, int)
    Xr, yr = _sub(X, y, max_samples, random_state)
    u = np.unique(yr); lm = {v: i+1 for i, v in enumerate(u)}
    yi = np.array([lm[v] for v in yr])
    yc = yi.reshape(-1,1).astype(float)
    rcf, _ = _simrel(np.hstack([yc, yc]), yi, p)
    rc = rcf[:,0]; HC = _fh(rc)
    sim, _ = _simrel(Xr, yi, p); NF = sim.shape[1]
    ICx = np.zeros(NF); bf, mm = 0, 0.0
    for i in range(NF):
        ICx[i] = _f2(sim[:,i], rc, HC)
        if ICx[i] > mm: mm, bf = ICx[i], i
    sel, vals, SN = [bf], [mm], sim[:, bf].copy()
    used = np.zeros(NF, bool); used[bf] = True
    for _ in range(1, NF):
        mj, nxt = 0.0, -1
        for i in range(NF):
            if used[i]: continue
            J = ICx[i] + _f2(SN, rc, HC) - _f3(sim[:,i], SN, rc, HC, ICx[i])
            if J > mj: mj, nxt = J, i
        if nxt == -1 or mj <= vals[-1]: break
        sel.append(nxt); vals.append(mj)
        SN = np.minimum(SN, sim[:, nxt]); used[nxt] = True
    return sorted(sel)


# Utilities

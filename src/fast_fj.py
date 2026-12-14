"""Faster implementations of FJMI, FJMIUR and FJMIIV.

The arithmetic follows fj_ref.py; the functions also return the selection
order and continue the search for matched budgets.
"""

import numpy as np
import fj_ref as R
H = R.H_cs

def fjmi_fast(X, y, max_samples=R.MAX_SAMPLES_FS, random_state=R.RANDOM_STATE,
              stop=True, continue_to=None, cache_bytes=2_000_000_000):
    X, y = np.asarray(X, float), np.asarray(y, int)
    d = X.shape[1]
    Xr, yr = R._sub(X, y, max_samples, random_state)
    rc = R.rel_cls(yr); Hc = H(rc)
    n = Xr.shape[0]; per = n * n * 8
    ncache = max(0, min(d, cache_bytes // per))
    cache = {}
    def rel(i):
        if i in cache: return cache[i]
        r = R.rel_lap(Xr[:, i])
        if len(cache) < ncache: cache[i] = r
        return r
    Ha = np.empty(d); Hac = np.empty(d); FC = np.empty(d)
    bf, mm = 0, 0.0
    for i in range(d):
        r = rel(i)
        Ha[i] = H(r); Hac[i] = H(np.minimum(r, rc))
        FC[i] = Ha[i] + Hc - Hac[i]           # FMI(r, rc)
        if FC[i] > mm: mm, bf = FC[i], i
    sel, vals, SN = [bf], [mm], R.rel_lap(Xr[:, bf])
    used = np.zeros(d, bool); used[bf] = True
    native_stop = None
    for _ in range(1, d):
        if native_stop is not None and (not stop) and continue_to is not None and len(sel) >= continue_to:
            break
        Hb = H(SN); bc = np.minimum(SN, rc); Hbc = H(bc)
        Ics = Hb + Hc - Hbc                     # FMI(SN, rc)
        mj, nxt = 0.0, -1
        for i in range(d):
            if used[i]: continue
            rx = rel(i)
            ab = np.minimum(rx, SN)
            iF = (Ha[i] + Hb + Hc + H(np.minimum(ab, rc))) - (H(ab) + Hac[i] + Hbc)
            J = FC[i] + Ics - iF
            if J > mj: mj, nxt = J, i
        if nxt == -1: break
        if mj <= vals[-1] and native_stop is None:
            native_stop = len(sel)
            if stop: break
        sel.append(nxt); vals.append(mj)
        SN = np.minimum(SN, R.rel_lap(Xr[:, nxt])); used[nxt] = True
    return {"selection_order": [int(s) for s in sel], "score_trace_full": [float(v) for v in vals],
            "native_stop": native_stop if native_stop is not None else len(sel)}

def fjmiur_fast(X, y, max_samples=R.MAX_SAMPLES_FS, random_state=R.RANDOM_STATE, **kw):
    Xi, yi = R.isur_mc(np.asarray(X, float), np.asarray(y, int))
    if len(np.unique(yi)) < 2: Xi, yi = X, y
    return fjmi_fast(Xi, yi, max_samples=max_samples, random_state=random_state, **kw)


def fjmiiv_cont(X, y, p=R.FJMIIV_P, max_samples=R.MAX_SAMPLES_FS, random_state=R.RANDOM_STATE,
                stop=True, continue_to=None):
    """FJMIIV with the arithmetic of fj_ref.fjmiiv_select; also returns the order and continues for matched budgets."""
    X, y = np.asarray(X, float), np.asarray(y, int)
    Xr, yr = R._sub(X, y, max_samples, random_state)
    u = np.unique(yr); lm = {v: i+1 for i, v in enumerate(u)}
    yi = np.array([lm[v] for v in yr])
    yc = yi.reshape(-1, 1).astype(float)
    rcf, _ = R._simrel(np.hstack([yc, yc]), yi, p)
    rc = rcf[:, 0]; HC = R._fh(rc)
    sim, _ = R._simrel(Xr, yi, p); NF = sim.shape[1]
    ICx = np.zeros(NF); bf, mm = 0, 0.0
    for i in range(NF):
        ICx[i] = R._f2(sim[:, i], rc, HC)
        if ICx[i] > mm: mm, bf = ICx[i], i
    sel, vals, SN = [bf], [mm], sim[:, bf].copy()
    used = np.zeros(NF, bool); used[bf] = True
    native_stop = None
    for _ in range(1, NF):
        if native_stop is not None and (not stop) and continue_to is not None and len(sel) >= continue_to:
            break
        mj, nxt = 0.0, -1
        for i in range(NF):
            if used[i]: continue
            J = ICx[i] + R._f2(SN, rc, HC) - R._f3(sim[:, i], SN, rc, HC, ICx[i])
            if J > mj: mj, nxt = J, i
        if nxt == -1: break
        if mj <= vals[-1] and native_stop is None:
            native_stop = len(sel)
            if stop: break
        sel.append(nxt); vals.append(mj)
        SN = np.minimum(SN, sim[:, nxt]); used[nxt] = True
    return {"selection_order": [int(s) for s in sel], "score_trace_full": [float(v) for v in vals],
            "native_stop": native_stop if native_stop is not None else len(sel)}
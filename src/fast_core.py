"""Faster implementation of DC-FJMI and its design variants.

Returns the full greedy order for native and matched-budget evaluation and
supports the ablation variants and the one-vs-rest and correlation-pool
variants. The arithmetic follows dc_ref.py.
"""

import numpy as np
from sklearn.feature_selection import mutual_info_classif
import dc_ref as R
H = R.fuzzy_entropy_colsum


def _ovr_relation(yr, k):
    m = (np.asarray(yr).ravel() == k)
    return (m[:, None] == m[None, :]).astype(float)


def corr_pool(X, kt, p, mi, top_k=R.TOP_K):
    """Candidate pool of exactly p features from correlation clustering.

    Average-linkage clustering on 1 - |Pearson r| into kt clusters, the top_k
    features of each cluster by the same information weights, then trimmed
    (lowest weight first) or filled (highest unchosen weight first) to p
    features. Ties are broken by feature index.
    """
    from sklearn.cluster import AgglomerativeClustering
    d = X.shape[1]
    if p >= d:
        return list(range(d))
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.corrcoef(X, rowvar=False)
    C = np.nan_to_num(C, nan=0.0)
    D = 1.0 - np.abs(C); np.fill_diagonal(D, 0.0); D = np.clip(D, 0.0, None)
    lab = AgglomerativeClustering(n_clusters=min(kt, d), metric="precomputed",
                                  linkage="average").fit(D).labels_
    order_mi = lambda idx: sorted(idx, key=lambda f: (-mi[f], f))
    reps = []
    for c in sorted(set(lab)):
        idx = [int(f) for f in np.where(lab == c)[0]]
        reps.extend(order_mi(idx)[:min(top_k, len(idx))])
    reps = order_mi(set(reps))
    if len(reps) > p:
        reps = reps[:p]
    elif len(reps) < p:
        rest = order_mi([f for f in range(d) if f not in set(reps)])
        reps = reps + rest[:p - len(reps)]
    return sorted(reps)


def select(X_train, y_train, target="Ck", pool="cdsc", weight_mode=R.CLASS_WEIGHT_MODE,
           cluster_ratio=R.CLUSTER_RATIO, k_min=R.CLUSTER_MIN, k_max=R.CLUSTER_MAX,
           max_samples=R.MAX_SAMPLES_FS, random_state=R.RANDOM_STATE,
           stop=True, continue_to=None, cache_bytes=2_000_000_000, progress=None, resume=None):
    X = np.asarray(X_train, float); y = np.asarray(y_train, int)
    n, d = X.shape
    kt = max(k_min, min(int(np.ceil(d * cluster_ratio)), k_max))
    if pool == "all":
        cand = list(range(d))
    else:
        if d > kt:
            cand, mi_w = R.cd_clustering(X, y, kt, rs=random_state)
        else:
            cand = list(range(d))
            try:
                mi_w = mutual_info_classif(X, y, discrete_features=False, random_state=random_state)
            except Exception:
                mi_w = np.ones(d)
        if pool == "corr":
            mi_c = np.maximum(mutual_info_classif(X, y, discrete_features=False,
                                                  random_state=random_state), R._EPS) \
                if d > kt else np.asarray(mi_w)
            cand = corr_pool(X, kt, len(cand), mi_c) if d > kt else cand
    Xr, yr = R._subsample(X, y, max_samples, random_state)
    classes = np.unique(yr)
    if target == "agg":
        C = {0: (yr[:, None] == yr[None, :]).astype(float)}; W = {0: 1.0}
    else:
        rel_t = R.relation_class_binary if target == "Ck" else _ovr_relation
        C = {int(k): rel_t(yr, k) for k in classes}
        W = R.compute_class_weights(yr, mode=weight_mode)
    keys = list(C.keys())
    m = Xr.shape[0]; ncache = max(1, int(cache_bytes // (m * m * 8)))
    cache = {}
    def rel(f):
        r = cache.get(f)
        if r is None:
            r = R.relation_laplacian(Xr[:, f])
            if len(cache) < ncache:
                cache[f] = r
        return r
    Hz = {k: H(C[k]) for k in keys}
    Hx, Hxz, IfC = {}, {}, {}
    for f in cand:
        r = rel(f); Hx[f] = H(r)
        Hxz[f] = {k: H(np.minimum(r, C[k])) for k in keys}
        IfC[f] = {k: Hx[f] + Hz[k] - Hxz[f][k] for k in keys}
    best_f, max_score = -1, -np.inf
    for f in cand:
        s = 0.0
        for k in keys:
            s += W[k] * IfC[f][k]
        if s > max_score:
            max_score, best_f = s, f
    selected, best_vals = [best_f], [max_score]
    SN = rel(best_f).copy(); used = {best_f}; native_stop = None
    if resume:   # rebuild state exactly: SN is the successive minimum in selection order
        selected = list(resume["selection_order"]); best_vals = list(resume["score_trace_full"])
        native_stop = resume.get("native_stop_partial")
        SN = rel(selected[0]).copy()
        for f in selected[1:]:
            SN = np.minimum(SN, rel(f))
        used = set(selected)
    while len(used) < len(cand):
        if native_stop is not None and (not stop) and continue_to is not None \
                and len(selected) >= continue_to:
            break
        Hy = H(SN)
        Hyz = {k: H(np.minimum(SN, C[k])) for k in keys}
        ISC = {k: Hy + Hz[k] - Hyz[k] for k in keys}
        best_J, next_f = -np.inf, -1
        for f in cand:
            if f in used:
                continue
            rxy = np.minimum(rel(f), SN); Hxy = H(rxy)
            score = 0.0
            for k in keys:
                iF = (Hx[f] + Hy + Hz[k] + H(np.minimum(rxy, C[k]))) - (Hxy + Hxz[f][k] + Hyz[k])
                score += W[k] * (IfC[f][k] + ISC[k] - iF)
            if score > best_J:
                best_J, next_f = score, f
        if next_f == -1:
            break
        if best_J <= best_vals[-1] and native_stop is None:
            native_stop = len(selected)
            if stop:
                break
        selected.append(next_f); best_vals.append(best_J)
        SN = np.minimum(SN, rel(next_f)); used.add(next_f)
        if progress: progress(selected, best_vals, native_stop)
    if native_stop is None:
        native_stop = len(selected)
    return {"selection_order": [int(s) for s in selected],
            "score_trace_full": [float(v) for v in best_vals],
            "candidates": [int(c) for c in cand], "n_candidates": len(cand),
            "native_stop": int(native_stop)}
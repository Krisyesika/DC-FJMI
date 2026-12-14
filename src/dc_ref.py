"""Reference implementation of DC-FJMI.

DC-FJMI (Class-Decomposed Fuzzy Joint Mutual Information) scores
each candidate feature jointly with the selected subset against one crisp
relation per class and combines the class-wise scores with class weights.
Before the greedy search, the candidate pool is compressed by clustering
the features on information-weighted values and keeping the most
informative features of each cluster. Selection stops when the best
candidate does not strictly improve the last accepted score.
"""

import warnings

import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_selection import mutual_info_classif
from sklearn.cluster import MiniBatchKMeans


# Shared configuration

RANDOM_STATE   = 42
OUTER_SPLITS   = 5
INNER_SPLITS   = 3
CALIB_CV       = 3
MAX_SAMPLES_FS = 2500
_EPS           = 1e-12

# Candidate compression
CLUSTER_RATIO = 0.10
CLUSTER_MIN   = 10
CLUSTER_MAX   = 250
TOP_K         = 3

# Class weighting: "balanced" (n/n_k) or "uniform" (1/K)
CLASS_WEIGHT_MODE = "balanced"


warnings.filterwarnings("ignore")
np.random.seed(RANDOM_STATE)


# Fuzzy relations and information measures (as in FJMI)

def relation_laplacian(x):
    """Feature relation exp(-|x_i - x_j|), as in FJMI."""
    x = np.asarray(x, float).ravel()
    return np.exp(-np.abs(x[:, None] - x[None, :]))


def relation_class_binary(y, k):
    """Per-class crisp relation: C_k(i, j) = 1 if y_i = k and y_j = k, else 0."""
    y = np.asarray(y).ravel()
    mask = (y == k)
    return np.outer(mask, mask).astype(float)


def fuzzy_entropy_colsum(rel):
    """Column-sum fuzzy entropy, as in FJMI."""
    n = rel.shape[0]
    cs = np.clip(np.sum(rel, axis=0) / n, _EPS, 1.0)
    return -np.sum(np.log2(cs)) / n


def F_MI(rx, ry):
    """Fuzzy mutual information of two relations, as in FJMI."""
    return fuzzy_entropy_colsum(rx) + fuzzy_entropy_colsum(ry) - \
           fuzzy_entropy_colsum(np.minimum(rx, ry))


def iF_MI(rx, ry, rz):
    """Fuzzy mutual information of a relation pair and a target relation, as in FJMI."""
    Hx = fuzzy_entropy_colsum(rx)
    Hy = fuzzy_entropy_colsum(ry)
    Hz = fuzzy_entropy_colsum(rz)
    rxy = np.minimum(rx, ry)
    rxz = np.minimum(rx, rz)
    ryz = np.minimum(ry, rz)
    rxyz = np.minimum(rxy, rz)
    return (Hx + Hy + Hz + fuzzy_entropy_colsum(rxyz)) - \
           (fuzzy_entropy_colsum(rxy) + fuzzy_entropy_colsum(rxz) +
            fuzzy_entropy_colsum(ryz))


# Class-decomposed scoring

def compute_class_weights(y, mode=CLASS_WEIGHT_MODE):
    """Class weights normalised to sum to one.

    balanced: w_k proportional to n / n_k
    uniform:  w_k = 1 / K
    """
    classes = np.unique(y)
    K       = len(classes)
    n       = len(y)
    counts  = {k: np.sum(y == k) for k in classes}

    if mode == "balanced":
        weights = {k: n / (K * counts[k]) for k in classes}
    else:
        weights = {k: 1.0 / K for k in classes}

    total = sum(weights.values())
    return {k: w / total for k, w in weights.items()}


def dc_score_first(rel_f, class_relations, weights):
    """Score of the first feature: sum_k w_k I(f; C_k)."""
    score = 0.0
    for k, Ck in class_relations.items():
        score += weights[k] * F_MI(rel_f, Ck)
    return score


def dc_score_joint(rel_f, SN, class_relations, weights):
    """Score of a candidate given the selected-subset relation SN.

    J(f | S) = sum_k w_k [I(f; C_k) + I(SN; C_k) - I({f, SN}; C_k)]
    """
    score = 0.0
    for k, Ck in class_relations.items():
        I_fCk   = F_MI(rel_f, Ck)
        I_SNCk  = F_MI(SN, Ck)
        I_fSNCk = iF_MI(rel_f, SN, Ck)
        Jk      = I_fCk + I_SNCk - I_fSNCk
        score  += weights[k] * Jk
    return score


# Information-weighted candidate compression

def cd_clustering(X, y, n_clust, top_k=TOP_K, rs=RANDOM_STATE):
    """Information-weighted feature clustering; returns the top features of each cluster."""
    n, d = X.shape
    try:
        mi = mutual_info_classif(X, y, discrete_features=False, random_state=rs)
    except Exception:
        mi = np.ones(d)
    mi = np.maximum(mi, _EPS)
    Xw = X * (mi / (mi.max() + _EPS))[None, :]
    kk = min(n_clust, d)
    km = MiniBatchKMeans(n_clusters=kk, random_state=rs, n_init="auto",
                         batch_size=min(256, max(32, n)))
    km.fit(Xw.T)
    reps = []
    for c in range(kk):
        idx = np.where(km.labels_ == c)[0]
        if len(idx) == 0:
            continue
        tk = min(top_k, len(idx))
        reps.extend(int(idx[p]) for p in np.argsort(-mi[idx])[:tk])
    return sorted(set(reps)), mi


# Subsampling

def _subsample(X, y, mx, rs):
    """Stratified subsample; falls back to simple random sampling on failure."""
    if X.shape[0] <= mx:
        return X, y
    try:
        _, Xs, _, ys = train_test_split(X, y, test_size=mx, stratify=y,
                                        random_state=rs)
        return Xs, ys
    except Exception:
        idx = np.random.RandomState(rs).choice(X.shape[0], mx, replace=False)
        return X[idx], y[idx]


# DC-FJMI feature selection

def dcfjmi_select(X_train, y_train, cluster_ratio=CLUSTER_RATIO,
                  k_min=CLUSTER_MIN, k_max=CLUSTER_MAX,
                  max_samples=MAX_SAMPLES_FS, weight_mode=CLASS_WEIGHT_MODE,
                  random_state=RANDOM_STATE, **kw):
    """Select features with DC-FJMI.

    1. Compress the candidate pool by information-weighted clustering.
    2. Subsample the training data for the relation matrices.
    3. Build the per-class relations C_k and the class weights w_k.
    4. Select the first feature by argmax_f sum_k w_k I(f; C_k).
    5. Add the best candidate while J(f | S) strictly exceeds the last
       accepted score; SN is updated by the element-wise minimum.
    """
    X = np.asarray(X_train, float)
    y = np.asarray(y_train, int)
    n, d = X.shape

    # candidate compression on the full training data
    kt = max(k_min, min(int(np.ceil(d * cluster_ratio)), k_max))
    if d > kt:
        cand, mi_w = cd_clustering(X, y, kt, rs=random_state)
    else:
        cand = list(range(d))
        try:
            mi_w = mutual_info_classif(X, y, discrete_features=False,
                                       random_state=random_state)
        except Exception:
            mi_w = np.ones(d)

    # subsample for the per-class relations
    Xr, yr = _subsample(X, y, max_samples, random_state)

    # per-class relations and class weights
    classes    = np.unique(yr)
    class_rels = {int(k): relation_class_binary(yr, k) for k in classes}
    weights    = compute_class_weights(yr, mode=weight_mode)

    # relation matrices of the candidate features
    rel_cache = {f: relation_laplacian(Xr[:, f]) for f in cand}

    # first feature
    best_f, max_score = -1, -np.inf
    for f in cand:
        s = dc_score_first(rel_cache[f], class_rels, weights)
        if s > max_score:
            max_score, best_f = s, f

    if best_f == -1:
        return [int(np.argmax(mi_w))], {
            "n_candidates": len(cand), "n_classes": len(classes),
            "weight_mode": weight_mode,
        }

    selected  = [best_f]
    best_vals = [max_score]
    SN        = rel_cache[best_f].copy()
    used      = set([best_f])

    # forward selection with strict-improvement stopping
    for step in range(1, len(cand)):
        best_J, next_f = -np.inf, -1
        for f in cand:
            if f in used:
                continue
            J = dc_score_joint(rel_cache[f], SN, class_rels, weights)
            if J > best_J:
                best_J, next_f = J, f

        if next_f == -1 or best_J <= best_vals[-1]:
            break

        selected.append(next_f)
        best_vals.append(best_J)
        SN = np.minimum(SN, rel_cache[next_f])
        used.add(next_f)

    diag = {
        "n_candidates": len(cand),
        "n_classes":    len(classes),
        "n_selected":   len(selected),
        "weight_mode":  weight_mode,
        "weights":      {int(k): round(w, 4) for k, w in weights.items()},
        "score_trace":  [round(v, 4) for v in best_vals],
    }
    diag["selection_order"]=[int(s) for s in selected]
    diag["score_trace_full"]=[float(v) for v in best_vals]
    diag["candidates"]=[int(c) for c in cand]
    return sorted(selected), diag

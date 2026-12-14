"""Comparator feature selectors and shared evaluation utilities.

Feature selectors: MI, mRMR, JMI, CMIM, ReliefF, CIFE and RF-Imp. The
information-theoretic selectors use histogram-based estimates on the
(subsampled) training data. The module also provides the preprocessing
pipeline, the classifier search spaces and the stability index used by
the benchmark runner.
"""

import warnings
from collections import Counter

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OrdinalEncoder, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier


# Shared configuration
RANDOM_STATE   = 42
OUTER_SPLITS   = 5
INNER_SPLITS   = 3
CALIB_CV       = 3
MAX_SAMPLES_FS = 2500
_BINS          = 10
warnings.filterwarnings("ignore")
np.random.seed(RANDOM_STATE)


# Subsampling
def _sub(X, y, mx, rs):
    """Stratified subsample to at most `mx` rows; falls back to random."""
    if X.shape[0] <= mx:
        return X, y
    from sklearn.model_selection import train_test_split
    try:
        _, Xs, _, ys = train_test_split(X, y, test_size=mx, stratify=y,
                                        random_state=rs)
        return Xs, ys
    except Exception:
        idx = np.random.RandomState(rs).choice(X.shape[0], mx, replace=False)
        return X[idx], y[idx]


# Histogram-based information-theoretic primitives
def _disc(x, bins=_BINS):
    """Uniformly discretise 1-D continuous array into bins (int in [0, bins))."""
    lo, hi = float(x.min()), float(x.max())
    if hi <= lo + 1e-12:
        return np.zeros(len(x), np.int64)
    return np.clip(
        np.floor((x - lo) / (hi - lo + 1e-12) * bins).astype(np.int64),
        0, bins - 1,
    )

def _ent(*arrays):
    """Joint Shannon entropy of one or more discrete 1-D arrays."""
    if len(arrays) == 1:
        _, cnts = np.unique(arrays[0].astype(np.int64), return_counts=True)
    else:
        mat = np.column_stack([a.astype(np.int64) for a in arrays])
        _, cnts = np.unique(mat, axis=0, return_counts=True)
    p = cnts / cnts.sum()
    return float(-np.sum(p * np.log2(p + 1e-12)))

def _mi_feat_cls(xi, y_d):
    """I(xi; y) between a continuous feature and the class label."""
    a = _disc(xi)
    return max(0.0, _ent(a) + _ent(y_d) - _ent(a, y_d))

def _mi_feat_feat(xi, xj):
    """I(xi; xj) between two continuous features."""
    a, b = _disc(xi), _disc(xj)
    return max(0.0, _ent(a) + _ent(b) - _ent(a, b))

def _joint_mi(xi, xj, y_d):
    """I((xi, xj); y) between a feature pair and the class label."""
    a, b = _disc(xi), _disc(xj)
    ab   = a * (_BINS + 1) + b
    return max(0.0, _ent(ab) + _ent(y_d) - _ent(ab, y_d))

def _cmi(xi, y_d, xj):
    """I(xi ; y | xj) via chain rule."""
    a, b, c = _disc(xi), y_d.astype(np.int64), _disc(xj)
    return max(0.0, _ent(a, c) + _ent(b, c) - _ent(c) - _ent(a, b, c))

def _cmi_pair_cond_y(xi, xj, y_d):
    """I(xi; xj | y), used by CIFE."""
    a, b = _disc(xi), _disc(xj)
    return max(0.0, _ent(a, y_d) + _ent(b, y_d) - _ent(y_d) - _ent(a, b, y_d))


# Subset size of the fixed-budget comparators
# Following Salem et al. (2021), the fixed-budget comparators select
# k = floor(d / 2) features. FJMI, FJMIUR, FJMIIV and DC-FJMI determine
# the subset size with their own stopping rule.
def _k(d: int) -> int:
    return max(1, d // 2)


# MI: univariate mutual information ranking
def mi_select(X, y, max_samples=MAX_SAMPLES_FS, random_state=RANDOM_STATE, **kw):
    """Select top-k features ranked by histogram-based I(xi ; y)."""
    X, y = np.asarray(X, float), np.asarray(y, int)
    Xr, yr = _sub(X, y, max_samples, random_state)
    d   = Xr.shape[1]
    y_d = (yr - yr.min()).astype(np.int64)
    mi  = np.array([_mi_feat_cls(Xr[:, i], y_d) for i in range(d)])
    order = np.argsort(mi)[::-1]
    return sorted([int(i) for i in order[:_k(d)]])


# mRMR: minimum redundancy maximum relevance (Peng et al., 2005)
def mrmr_select(X, y, max_samples=MAX_SAMPLES_FS, random_state=RANDOM_STATE, **kw):
    """Greedy forward, k = floor(d/2): J(xi) = I(xi;y) - (1/|S|)*sum I(xi;xj)."""
    X, y = np.asarray(X, float), np.asarray(y, int)
    Xr, yr = _sub(X, y, max_samples, random_state)
    d   = Xr.shape[1]
    k   = _k(d)
    y_d = (yr - yr.min()).astype(np.int64)

    mi_xy = np.array([_mi_feat_cls(Xr[:, i], y_d) for i in range(d)])
    bf    = int(np.argmax(mi_xy))
    sel   = [bf]
    used  = np.zeros(d, bool); used[bf] = True

    while len(sel) < k:
        best_J, nxt = -np.inf, -1
        for i in range(d):
            if used[i]: continue
            red = float(np.mean([_mi_feat_feat(Xr[:, i], Xr[:, j]) for j in sel]))
            J   = mi_xy[i] - red
            if J > best_J:
                best_J, nxt = J, i
        if nxt == -1: break
        sel.append(nxt); used[nxt] = True

    return sorted(sel)


# JMI: joint mutual information (Yang and Moody, 1999)
def jmi_select(X, y, max_samples=MAX_SAMPLES_FS, random_state=RANDOM_STATE, **kw):
    """Greedy forward, k = floor(d/2): J(xi) = (1/|S|)*sum I((xi,xj);y)."""
    X, y = np.asarray(X, float), np.asarray(y, int)
    Xr, yr = _sub(X, y, max_samples, random_state)
    d   = Xr.shape[1]
    k   = _k(d)
    y_d = (yr - yr.min()).astype(np.int64)

    mi_xy = np.array([_mi_feat_cls(Xr[:, i], y_d) for i in range(d)])
    bf    = int(np.argmax(mi_xy))
    sel   = [bf]
    used  = np.zeros(d, bool); used[bf] = True

    while len(sel) < k:
        best_J, nxt = -np.inf, -1
        for i in range(d):
            if used[i]: continue
            J = float(np.mean([_joint_mi(Xr[:, i], Xr[:, j], y_d) for j in sel]))
            if J > best_J:
                best_J, nxt = J, i
        if nxt == -1: break
        sel.append(nxt); used[nxt] = True

    return sorted(sel)


# CMIM: conditional mutual information maximisation (Fleuret, 2004)
def cmim_select(X, y, max_samples=MAX_SAMPLES_FS, random_state=RANDOM_STATE, **kw):
    """Greedy forward, k = floor(d/2): J(xi) = min_{xj in S} I(xi ; y | xj)."""
    X, y = np.asarray(X, float), np.asarray(y, int)
    Xr, yr = _sub(X, y, max_samples, random_state)
    d   = Xr.shape[1]
    k   = _k(d)
    y_d = (yr - yr.min()).astype(np.int64)

    mi_xy = np.array([_mi_feat_cls(Xr[:, i], y_d) for i in range(d)])
    bf    = int(np.argmax(mi_xy))
    sel   = [bf]
    used  = np.zeros(d, bool); used[bf] = True

    while len(sel) < k:
        best_J, nxt = -np.inf, -1
        for i in range(d):
            if used[i]: continue
            J = float(min(_cmi(Xr[:, i], y_d, Xr[:, j]) for j in sel))
            if J > best_J:
                best_J, nxt = J, i
        if nxt == -1: break
        sel.append(nxt); used[nxt] = True

    return sorted(sel)


# ReliefF: instance-based filter (Kononenko, 1994)
def relieff_select(X, y, n_neighbors=10,
                   max_samples=MAX_SAMPLES_FS, random_state=RANDOM_STATE, **kw):
    """Score all features via ReliefF weights; return top-k, k = floor(d/2)."""
    X, y = np.asarray(X, float), np.asarray(y, int)
    Xr, yr = _sub(X, y, max_samples, random_state)
    n, d   = Xr.shape

    rng = Xr.max(0) - Xr.min(0); rng[rng < 1e-12] = 1.0
    Xn  = (Xr - Xr.min(0)) / rng

    classes = np.unique(yr)
    p_cls   = {c: (yr == c).sum() / n for c in classes}
    W       = np.zeros(d)

    for i in np.random.RandomState(random_state).permutation(n):
        xi, yi = Xn[i], yr[i]

        same = np.where(yr == yi)[0]; same = same[same != i]
        if len(same) == 0:
            continue
        k_h  = min(n_neighbors, len(same))
        hits = same[np.argsort(np.sum((Xn[same] - xi) ** 2, axis=1))[:k_h]]
        W   -= np.mean(np.abs(Xn[hits] - xi), axis=0)

        for c in classes:
            if c == yi:
                continue
            other = np.where(yr == c)[0]
            if len(other) == 0:
                continue
            k_m    = min(n_neighbors, len(other))
            misses = other[np.argsort(np.sum((Xn[other] - xi) ** 2, axis=1))[:k_m]]
            weight = p_cls[c] / (1.0 - p_cls.get(yi, 0.0) + 1e-12)
            W     += weight * np.mean(np.abs(Xn[misses] - xi), axis=0)

    W    /= n
    order = np.argsort(W)[::-1]
    return sorted([int(i) for i in order[:_k(d)]])


# CIFE: conditional infomax feature extraction (Lin and Tang, 2006)
# J(xi) = I(xi;y) - sum I(xi;xj) + sum I(xi;xj|y)
def cife_select(X, y, max_samples=MAX_SAMPLES_FS, random_state=RANDOM_STATE, **kw):
    """Greedy forward, k = floor(d/2):
       J(xi) = I(xi;y) - sum I(xi;xj) + sum I(xi;xj|y)."""
    X, y = np.asarray(X, float), np.asarray(y, int)
    Xr, yr = _sub(X, y, max_samples, random_state)
    d   = Xr.shape[1]
    k   = _k(d)
    y_d = (yr - yr.min()).astype(np.int64)

    mi_xy = np.array([_mi_feat_cls(Xr[:, i], y_d) for i in range(d)])
    bf    = int(np.argmax(mi_xy))
    sel   = [bf]
    used  = np.zeros(d, bool); used[bf] = True

    while len(sel) < k:
        best_J, nxt = -np.inf, -1
        for i in range(d):
            if used[i]: continue
            red  = sum(_mi_feat_feat(Xr[:, i], Xr[:, j])      for j in sel)
            comp = sum(_cmi_pair_cond_y(Xr[:, i], Xr[:, j], y_d) for j in sel)
            J    = mi_xy[i] - red + comp
            if J > best_J:
                best_J, nxt = J, i
        if nxt == -1: break
        sel.append(nxt); used[nxt] = True

    return sorted(sel)


# RF-Imp: random forest Gini importance
def rf_imp_select(X, y, n_estimators=200,
                  max_samples=MAX_SAMPLES_FS, random_state=RANDOM_STATE, **kw):
    """Top-k features by random forest (Gini) importance, k = floor(d/2).

    The selection forest uses 200 trees and is separate from the random
    forest classifier in models().
    """
    X, y = np.asarray(X, float), np.asarray(y, int)
    Xr, yr = _sub(X, y, max_samples, random_state)
    d  = Xr.shape[1]
    k  = _k(d)
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
    )
    rf.fit(Xr, yr)
    order = np.argsort(rf.feature_importances_)[::-1]
    return sorted([int(i) for i in order[:k]])


# Utilities

def nogueira_phi(sel_lists, M_features):
    """Nogueira's stability index Phi (Nogueira, Sechidis, Brown 2018, JMLR).

    Bounded above by 1 (perfect stability); approaches 0 for random
    selection (correction-for-chance); valid for variable-size subsets.
    Returns NaN if undefined (single fold, k_bar=0, or k_bar=d).

    Parameters
    ----------
    sel_lists : list of list[int]
        Selected feature indices per fold (0-indexed).
    M_features : int
        Total feature count.

    Reference
    ---------
    Nogueira, Sechidis, Brown (2018), "On the Stability of Feature Selection
    Algorithms", Journal of Machine Learning Research 18(174):1-54.
    https://jmlr.org/papers/v18/17-514.html
    """
    sel = [list(s) for s in sel_lists if s]
    M   = len(sel)
    d   = int(M_features)

    if M < 2 or d <= 0:
        return float("nan")

    # M x d binary indicator matrix
    Z = np.zeros((M, d), dtype=float)
    for i, s in enumerate(sel):
        idx = [int(f) for f in s if 0 <= int(f) < d]
        if idx:
            Z[i, idx] = 1.0

    p_hat = Z.mean(axis=0)
    s_sq  = (M / (M - 1)) * p_hat * (1.0 - p_hat)        # unbiased Bernoulli variance
    k_bar = float(p_hat.sum())
    denom = (k_bar / d) * (1.0 - k_bar / d)

    if denom <= 1e-12:                                    # undefined for empty or full subsets
        return float("nan")

    return float(1.0 - s_sq.mean() / denom)


def prune(X_df, y, mn=OUTER_SPLITS):
    """Drop classes with fewer than `mn` instances (required for stratified CV)."""
    cnt  = Counter(y); keep = {c for c, n in cnt.items() if n >= mn}
    mask = np.isin(y, list(keep))
    return (X_df.loc[mask].reset_index(drop=True),
            y[mask],
            {c: n for c, n in cnt.items() if c not in keep})


def det_cols(X_df):
    """Detect numeric vs categorical columns (heuristic: integer + low cardinality)."""
    cat = X_df.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    num = []
    for c in X_df.columns:
        if c in cat: continue
        iil = pd.api.types.is_integer_dtype(X_df[c])
        if not iil and pd.api.types.is_float_dtype(X_df[c]):
            v = X_df[c].dropna(); iil = len(v) > 0 and np.all(np.mod(v, 1) == 0)
        if iil and X_df[c].nunique() < 20:
            cat.append(c)
        else:
            num.append(c)
    return num, cat


class CSel(TransformerMixin, BaseEstimator):
    """Column selector by integer index list (post-preprocessing)."""
    def __init__(self, idx=None): self.idx = idx
    def fit(self, X, y=None): return self
    def transform(self, X):
        return X[:, self.idx] if self.idx and len(self.idx) > 0 \
            else np.empty((X.shape[0], 0))


def build_preprocessor(num_cols, cat_cols):
    """Imputation and scaling to [0, 1] for numeric and categorical columns.

    Both branches end with MinMaxScaler, which the distance- and kernel-based
    methods require.
    """
    txs = [("num", Pipeline([
                ("i", SimpleImputer(strategy="median")),
                ("s", MinMaxScaler()),
            ]), num_cols)]
    if cat_cols:
        txs.append(("cat", Pipeline([
                ("i", SimpleImputer(strategy="most_frequent")),
                ("o", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
                ("s", MinMaxScaler()),
            ]), cat_cols))
    return ColumnTransformer(txs, remainder="drop")


def models():
    """Classifiers and hyperparameter grids. SVM probabilities come from the outer calibration."""
    return {
        "KNN": (KNeighborsClassifier(),
                [{"clf__n_neighbors": [3, 5, 7],
                  "clf__weights": ["uniform", "distance"]}]),
        "SVM": (SVC(probability=False, random_state=RANDOM_STATE),
                [{"clf__C": [1, 10], "clf__kernel": ["rbf"],
                  "clf__class_weight": [None, "balanced"]}]),
        "RF":  (RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
                [{"clf__n_estimators": [100, 500],
                  "clf__class_weight": [None, "balanced"]}]),
    }

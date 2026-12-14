"""Evaluation of one (method, dataset, outer fold) task.

Feature selection is fitted inside the classification pipeline, so that it
only sees the training part of every fit (inner cross-validation, refit and
calibration). Each result cell is written atomically as a JSON file.
"""

import os, sys, json, time, hashlib, traceback, platform, pickle
import numpy as np
from collections import Counter
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, balanced_accuracy_score
import baselines_q1 as B
import fast_b as FB, fast_fj as FF, fast_core as FC

CODE_VERSION = "dcfjmi-final-v1.2-fjmiur-isur-mc"
SEED = 42
KS = (5, 10, 15)
NATIVE_11 = ["MI", "ReliefF", "RF-Imp", "JMI", "mRMR", "CMIM", "CIFE", "FJMI", "FJMIUR", "FJMIIV", "DC-FJMI"]
METHODS = {
    "MI": ("rank", "mi"), "ReliefF": ("rank", "relieff"), "RF-Imp": ("rank", "rfimp"),
    "JMI": ("greedyB", "jmi"), "mRMR": ("greedyB", "mrmr"), "CMIM": ("greedyB", "cmim"), "CIFE": ("greedyB", "cife"),
    "FJMI": ("fj", "fjmi"), "FJMIUR": ("fj", "fjmiur"), "FJMIIV": ("fjiv", None),
    "DC-FJMI": ("core", dict(target="Ck", pool="cdsc")),
    "DC-FJMI-OvR": ("core", dict(target="OvR", pool="cdsc")),
    "DC-FJMI-CorrPool": ("core", dict(target="Ck", pool="corr")),
    "A0": ("core", dict(target="agg", pool="all")),
    "A1": ("core", dict(target="Ck", pool="all")),
    "A2": ("core", dict(target="agg", pool="cdsc")),
    "DC-FJMI-uniform": ("core", dict(target="Ck", pool="cdsc", weight_mode="uniform")),
}
# budget arms per method: N = native, M = matched (k = 5, 10, 15)
ARMS = {m: ("N", "M") for m in NATIVE_11}
ARMS.update({"DC-FJMI-OvR": ("M",), "DC-FJMI-CorrPool": ("M",),
             "A0": ("N",), "A1": ("N",), "A2": ("N",), "DC-FJMI-uniform": ("N",)})
# ablation variant A3 and the balanced weighting are DC-FJMI itself

CFG = {"root": ".", "cache_bytes": 1_000_000_000, "code_hash": None, "host": None, "trace": False}
TRACE = []


class FitTracer(TransformerMixin, BaseEstimator):
    """Identity step used by the leakage test (CFG['trace'] = True).

    Records the original row ids and a hash of y for every fit of the
    pipeline (inner cross-validation, refit and calibration).
    """
    def fit(self, X, y=None):
        TRACE.append({"rows": [int(i) for i in X.index],
                      "y_sha256": hashlib.sha256(np.asarray(y, dtype=np.int64).tobytes()).hexdigest()})
        return self

    def transform(self, X):
        return X


def _p(*a): return os.path.join(CFG["root"], *a)


def atomic_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def heartbeat(**kw):
    kw.update(pid=os.getpid(), t=time.strftime("%Y-%m-%d %H:%M:%S"))
    try:
        atomic_json(_p("heartbeat", f"{os.getpid()}.json"), kw)
    except Exception:
        pass


class Infeasible(Exception):
    pass


# Selectors
def run_selector(method, X, y, seed, need_k, ckpt_path=None):
    """Run a feature selector on the training data.

    Returns dict(order, native_n, trace, n_candidates). ``order`` is the
    greedy or ranking order, long enough for the native subset and, if
    ``need_k`` is set, the matched-budget prefixes.
    """
    typ, arg = METHODS[method]
    d = X.shape[1]
    if typ == "rank":
        s, o, tr = FB.rank_select(arg, X, y, random_state=seed)
        return {"order": o, "native_n": B._k(d), "trace": tr, "n_candidates": d}
    if typ == "greedyB":
        budget = min(d, max(B._k(d), need_k or 0))
        s, o, tr = FB.greedy_select(arg, X, y, k=budget, random_state=seed)
        return {"order": o, "native_n": B._k(d), "trace": tr, "n_candidates": d}
    if typ == "fj":
        fn = FF.fjmi_fast if arg == "fjmi" else FF.fjmiur_fast
        r = fn(X, y, random_state=seed, stop=need_k is None, continue_to=need_k,
               cache_bytes=CFG["cache_bytes"])
        return {"order": r["selection_order"], "native_n": r["native_stop"],
                "trace": r["score_trace_full"], "n_candidates": d}
    if typ == "fjiv":
        r = FF.fjmiiv_cont(X, y, random_state=seed, stop=need_k is None, continue_to=need_k)
        return {"order": r["selection_order"], "native_n": r["native_stop"],
                "trace": r["score_trace_full"], "n_candidates": d}
    if typ == "core":
        resume = None
        if ckpt_path and os.path.exists(ckpt_path):
            try:
                resume = json.load(open(ckpt_path))
            except Exception:
                resume = None
        last = [time.time()]
        def progress(sel, vals, ns):
            heartbeat(stage="greedy", method=method, n_selected=len(sel))
            if ckpt_path and time.time() - last[0] > 60:
                atomic_json(ckpt_path, {"selection_order": sel, "score_trace_full": vals,
                                        "native_stop_partial": ns})
                last[0] = time.time()
        r = FC.select(X, y, random_state=seed, stop=need_k is None, continue_to=need_k,
                      cache_bytes=CFG["cache_bytes"], progress=progress, resume=resume, **arg)
        return {"order": r["selection_order"], "native_n": r["native_stop"],
                "trace": r["score_trace_full"], "n_candidates": r["n_candidates"],
                "candidates": r["candidates"]}
    raise ValueError(method)


_MEM = {}
STATS = {"hits": 0, "misses": 0, "compute_s": 0.0, "calls": []}


def selector_key(method, seed, need_k, X, y, ctx):
    h = hashlib.sha256()
    # the code hash is part of the key, so a code change creates new cache entries
    h.update(json.dumps([CODE_VERSION, CFG.get("code_hash"), method, repr(METHODS[method]), seed, need_k,
                         ctx["dataset"], ctx["colnames"], list(X.shape)]).encode())
    h.update(np.ascontiguousarray(X, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(y, dtype=np.int64).tobytes())
    return h.hexdigest()


def cached_selection(method, seed, need_k, X, y, ctx):
    key = selector_key(method, seed, need_k, X, y, ctx)
    if key in _MEM:
        STATS["hits"] += 1; return _MEM[key], key
    path = _p("cache", method, key + ".json")
    if os.path.exists(path):
        try:
            r = json.load(open(path)); _MEM[key] = r; STATS["hits"] += 1; return r, key
        except Exception:
            pass
    STATS["misses"] += 1
    t = time.time()
    r = run_selector(method, X, y, seed, need_k, ckpt_path=_p("cache", method, key + ".partial.json"))
    r["compute_s"] = time.time() - t
    r["n_rows"] = int(X.shape[0])
    STATS["compute_s"] += r["compute_s"]
    atomic_json(path, r)
    try:
        os.remove(_p("cache", method, key + ".partial.json"))
    except OSError:
        pass
    _MEM[key] = r
    return r, key


class FoldSchemaPreprocessor(TransformerMixin, BaseEstimator):
    """Preprocessing whose column schema is learned in each fit.

    The numeric or categorical type of each column (det_cols), the imputation
    and the scaling are fitted on the training subset of each fit (inner
    training, refit and calibration). The output is a float DataFrame with
    the column order of this fit.
    """
    def fit(self, X, y=None):
        nc, cc = B.det_cols(X)
        self.num_cols_, self.cat_cols_ = [str(c) for c in nc], [str(c) for c in cc]
        self.colnames_ = self.num_cols_ + self.cat_cols_
        self.pre_ = B.build_preprocessor(nc, cc).fit(X, y)
        return self

    def transform(self, X):
        import pandas as pd
        Xt = self.pre_.transform(X)
        if hasattr(Xt, "toarray"):
            Xt = Xt.toarray()
        return pd.DataFrame(np.asarray(Xt, float), columns=self.colnames_)


class CachedSelector(TransformerMixin, BaseEstimator):
    def __init__(self, method=None, k=None, need_k=None, seed=SEED, ctx=None):
        self.method, self.k, self.need_k, self.seed, self.ctx = method, k, need_k, seed, ctx

    def fit(self, X, y):
        cols = [str(c) for c in X.columns] if hasattr(X, "columns") else list(self.ctx["colnames"])
        ctx = dict(self.ctx, colnames=cols)            # column names of this fit
        X = np.asarray(X, float); y = np.asarray(y, int)
        r, key = cached_selection(self.method, self.seed, self.need_k, X, y, ctx)
        if self.k is None:
            idx = r["order"][:r["native_n"]]
        else:
            if len(r["order"]) < self.k:
                raise Infeasible(f"{self.method}: only {len(r['order'])} features reachable, k={self.k}")
            idx = r["order"][:self.k]
        if len(idx) == 0:
            raise Infeasible(f"{self.method}: empty selection")
        self.selected_ = sorted(int(i) for i in idx)
        self.colnames_ = cols
        self.selected_names_ = [cols[i] for i in self.selected_]
        self.key_, self.n_rows_ = key, int(X.shape[0])
        STATS["calls"].append({"key": key[:16], "n_rows": int(X.shape[0]), "k": self.k,
                               "n_sel": len(self.selected_)})
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.selected_]


# Data
def load_dataset(name):
    with open(os.path.join(CFG.get("data_dir") or _p("data"), name + ".pkl"), "rb") as f:
        return pickle.load(f)          # dict(X_df, y, sha256)


def cell_path(method, ds, fi, clf, arm, k):
    tag = "native" if arm == "N" else f"k{k}"
    return _p("results", method, ds, f"f{fi}_{clf}_{tag}.json")


def task_cells(method, ds, fi):
    out = []
    for clf in ("KNN", "SVM", "RF"):
        for arm in ARMS[method]:
            for k in ([None] if arm == "N" else KS):
                out.append((clf, arm, k))
    return out


def task_done(method, ds, fi):
    return all(os.path.exists(cell_path(method, ds, fi, c, a, k)) for c, a, k in task_cells(method, ds, fi))


def peak_rss_mb():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return round(getattr(mi, "peak_wset", mi.rss) / 2**20, 1)
    except Exception:
        return None


def run_task(method, ds, fi, root, cache_bytes, code_hash=None, host=None):
    CFG["root"] = root; CFG["cache_bytes"] = cache_bytes; CFG["code_hash"] = code_hash; CFG["host"] = host
    claim = _p("claims", f"{method}__{ds}__f{fi}.json")
    if not os.path.exists(claim):
        atomic_json(claim, {"method": method, "dataset": ds, "fold": fi, "host": host, "claimed": time.strftime("%Y-%m-%d %H:%M:%S")})
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    D = load_dataset(ds)
    X_df, y = D["X_df"], D["y"]
    tri, tei = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X_df, y))[fi]
    Xtr, Xte, ytr, yte = X_df.iloc[tri], X_df.iloc[tei], y[tri], y[tei]
    orig_cols = [str(c) for c in X_df.columns]
    seed = SEED + fi
    need_k = max(KS) if "M" in ARMS[method] else None
    ctx = {"dataset": ds}
    labels = sorted(np.unique(y).tolist())
    mc = min(Counter(ytr).values())
    ik = max(2, min(B.INNER_SPLITS, mc))
    done = 0
    for cn, (cb, pg) in B.models().items():
        if cn == "RF":
            cb = clone(cb).set_params(n_jobs=1)
        for arm in ARMS[method]:
            for k in ([None] if arm == "N" else KS):
                path = cell_path(method, ds, fi, cn, arm, k)
                if os.path.exists(path):
                    continue
                heartbeat(stage="cell", method=method, dataset=ds, fold=fi, clf=cn, arm=arm, k=k)
                STATS.update(hits=0, misses=0, compute_s=0.0, calls=[])
                t0 = time.time()
                rec = {"method": method, "dataset": ds, "fold": fi, "classifier": cn,
                       "arm": "native" if arm == "N" else "matched", "k_requested": k,
                       "code_version": CODE_VERSION, "code_sha256": CFG["code_hash"], "host": CFG["host"], "data_sha256": D["sha256"],
                       "train_idx_sha256": hashlib.sha256(np.asarray(tri).tobytes()).hexdigest(),
                       "test_idx_sha256": hashlib.sha256(np.asarray(tei).tobytes()).hexdigest(),
                       "min_class_outer_train": int(mc), "inner_splits": int(ik), "labels": labels,
                       "d": len(orig_cols)}
                try:
                    if mc < 4:
                        rec["status"] = "ERROR_CALIB_INFEASIBLE"
                        raise StopIteration
                    steps = [("trace", FitTracer())] if CFG["trace"] else []
                    del TRACE[:]
                    pipe = Pipeline(steps + [("pre", FoldSchemaPreprocessor()),
                                     ("sel", CachedSelector(method, k, need_k, seed, ctx)),
                                     ("clf", clone(cb))])
                    gs = GridSearchCV(pipe, pg, cv=StratifiedKFold(ik, shuffle=True, random_state=seed),
                                      scoring="f1_macro", n_jobs=1, refit=True, error_score="raise")
                    gs.fit(Xtr, ytr)
                    cvn = B.CALIB_CV if mc >= 2 * B.CALIB_CV else 2
                    fm = CalibratedClassifierCV(clone(gs.best_estimator_), method="sigmoid", cv=cvn, n_jobs=1)
                    fm.fit(Xtr, ytr)
                    yp = fm.predict(Xte); pr = fm.predict_proba(Xte)
                    if CFG["trace"]:
                        rec["fit_trace"] = list(TRACE)
                    ref_sel = gs.best_estimator_.named_steps["sel"].selected_names_
                    cal_sels = [c.estimator.named_steps["sel"].selected_names_ for c in fm.calibrated_classifiers_]
                    union = sorted(set().union(*map(set, cal_sels)))      # union by column name
                    cat_ref = gs.best_estimator_.named_steps["pre"].cat_cols_
                    cat_cal = [c.estimator.named_steps["pre"].cat_cols_ for c in fm.calibrated_classifiers_]
                    rec.update({
                        "status": "OK",
                        "accuracy": float(accuracy_score(yte, yp)),
                        "macro_f1": float(f1_score(yte, yp, average="macro", zero_division=0)),
                        "mcc": float(matthews_corrcoef(yte, yp)),
                        "balanced_accuracy": float(balanced_accuracy_score(yte, yp)),
                        "best_params": {kk: (vv if isinstance(vv, (int, float, str)) or vv is None else str(vv))
                                        for kk, vv in gs.best_params_.items()},
                        "calibration_cv": int(cvn),
                        "k_refit": len(ref_sel), "k_calibration_models": [len(s) for s in cal_sels],
                        "k_union_ensemble": len(union),
                        "selected_refit_names": list(ref_sel),
                        "selected_calibration_names": [list(s) for s in cal_sels],
                        "categorical_cols_refit": cat_ref, "categorical_cols_calibration": cat_cal,
                        "y_true": [int(v) for v in yte], "y_pred": [int(v) for v in yp],
                        "proba_classes": [int(c) for c in fm.classes_],
                        "proba": np.round(pr, 6).tolist(),
                    })
                except StopIteration:
                    pass
                except Infeasible as e:
                    rec.update(status="INFEASIBLE", reason=str(e))
                except MemoryError as e:
                    # treated as ERROR and retried; never marked RESOURCE_GUARD automatically
                    rec.update(status="ERROR", reason="MemoryError: " + str(e), traceback=traceback.format_exc())
                except Exception as e:
                    rec.update(status="ERROR", reason=repr(e), traceback=traceback.format_exc())
                rec.update({"cache_hits": STATS["hits"], "cache_misses": STATS["misses"],
                            "selector_compute_s_this_cell": STATS["compute_s"],
                            "selector_calls": STATS["calls"], "wall_s": time.time() - t0,
                            "peak_rss_mb_worker": peak_rss_mb()})
                if rec["status"] == "ERROR":
                    atomic_json(_p("errors", method, ds, os.path.basename(path)), rec)
                    continue          # errors are not marked as done, so they are retried
                atomic_json(path, rec)
                done += 1
    heartbeat(stage="task_done", method=method, dataset=ds, fold=fi)
    return method, ds, fi, done


def environment_info():
    import sklearn, scipy, pandas
    return {"python": sys.version, "platform": platform.platform(), "processor": platform.processor(),
            "cpu_count": os.cpu_count(), "numpy": np.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__, "pandas": pandas.__version__, "code_version": CODE_VERSION,
            "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}
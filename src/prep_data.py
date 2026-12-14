"""Download, preprocessing and checksum manifest of the benchmark datasets."""

import os, json, hashlib, pickle, numpy as np, pandas as pd

HD = {"SRBCT": "openml:45101", "lung": "scikit-feature lung.mat"}
LUNG_URL = "https://jundongl.github.io/scikit-feature/files/datasets/lung.mat"
LUNG_SHA = "ecd10b5edd8bd5c710ffb4c0c90c832d6279124331c16b8e71e82ba6f0db4f79"


def data_sha(X_df, y):
    h = hashlib.sha256()
    h.update(json.dumps([str(c) for c in X_df.columns] + [str(t) for t in X_df.dtypes]).encode())
    h.update(pd.util.hash_pandas_object(X_df, index=False).values.tobytes())
    h.update(np.asarray(y, dtype=np.int64).tobytes())
    return h.hexdigest()


def _hd(name, cache_dir):
    from sklearn.datasets import fetch_openml
    if name == "SRBCT":
        b = fetch_openml(data_id=45101, as_frame=True, parser="auto", data_home=cache_dir)
        return b.data, np.unique(b.target.astype(str), return_inverse=True)[1]
    import scipy.io as sio, urllib.request
    p = os.path.join(cache_dir, "lung", "lung.mat")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if not os.path.exists(p):
        urllib.request.urlretrieve(LUNG_URL, p + ".part"); os.replace(p + ".part", p)
    sha = hashlib.sha256(open(p, "rb").read()).hexdigest()
    if sha != LUNG_SHA:
        raise RuntimeError(f"lung.mat SHA-256 mismatch: {sha}")
    m = sio.loadmat(p)
    X = pd.DataFrame(m["X"], columns=[f"f{i}" for i in range(m["X"].shape[1])])
    return X, np.unique(m["Y"].ravel(), return_inverse=True)[1]


def prepare(names, out_dir, cache_dir, local_dataset_dir="dataset"):
    import data_loader as DL, baselines_q1 as B
    DL.BASE_PATH = local_dataset_dir
    os.makedirs(out_dir, exist_ok=True); os.makedirs(cache_dir, exist_ok=True)
    man_path = os.path.join(out_dir, "manifest.json")
    man = json.load(open(man_path)) if os.path.exists(man_path) else {}
    reg = {r[0]: r for r in DL.DATASET_REGISTRY}
    for nm in names:
        p = os.path.join(out_dir, nm + ".pkl")
        if os.path.exists(p) and nm in man:
            print(f"  [{nm}] already prepared (sha {man[nm]['sha256'][:12]})"); continue
        if nm in HD:
            Xr, yr = _hd(nm, cache_dir); src = HD[nm]
        else:
            r = reg[nm]; Xr, yr = DL.load_dataset(*r); src = f"uci:{r[1]} / {r[2]} / {r[3]}"
        X, y, dropped = B.prune(Xr.copy(), np.asarray(yr).copy())
        sha = data_sha(X, y)
        with open(p + ".tmp", "wb") as f:
            pickle.dump({"X_df": X, "y": np.asarray(y, int), "sha256": sha}, f)
        os.replace(p + ".tmp", p)
        cls = {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}
        man[nm] = {"source": src, "n": int(len(y)), "d": int(X.shape[1]), "classes": cls,
                   "dropped_small_classes": {str(k): int(v) for k, v in dropped.items()},
                   "n_missing_cells": int(X.isna().sum().sum()), "sha256": sha}
        json.dump(man, open(man_path + ".tmp", "w"), indent=1); os.replace(man_path + ".tmp", man_path)
        print(f"  [{nm}] n={len(y)} d={X.shape[1]} C={len(cls)} sha={sha[:12]}")
    return man
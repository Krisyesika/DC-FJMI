"""Loading of the UCI benchmark datasets.

Each dataset is obtained from the UCI repository through ucimlrepo, from
scikit-learn or OpenML, or from a local Excel file in BASE_PATH, in this
order. Labels are encoded as contiguous integers 0..K-1, and classes with
fewer than five instances are removed so that stratified five-fold
cross-validation is possible.

    from data_loader import load_all_datasets
    for name, X_df, y in load_all_datasets():
        print(name, X_df.shape, len(set(y)))
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

BASE_PATH = "dataset"


# Datasets loaded without ucimlrepo
# id=270 (GasSensor): ucimlrepo returns only the first batch with a single
# label, so the OpenML copy is used instead.
# id=325 (Sensorless): not available through ucimlrepo.
UCIMLREPO_UNSUPPORTED = {270, 325}


# Target column for datasets with several target columns
# (targets spread over one-hot columns are handled by _MULTICOLUMN_PARSERS)
UCIMLREPO_TARGET_COL: dict = {}


# Dataset registry: (name, uci_id, sklearn_loader, local_file, target_col)
# sklearn_loader is a scikit-learn loader name (e.g. "load_wine") or
# an OpenML name prefixed with "fetch_openml:" (e.g. "fetch_openml:satimage").
DATASET_REGISTRY = [
    ("Wine",        109, "load_wine",                  "wine.xlsx",                "class"),
    ("Glass",        42, None,                         "glass.xlsx",               "class"),
    ("Ecoli",        39, None,                         "ecoli.xlsx",               "class"),
    ("Dermatology",  33, None,                         "dermatology.xlsx",         "class"),
    ("Vehicle",     149, None,                         "vehicle.xlsx",             "class"),
    ("Yeast",       110, None,                         "yeast.xlsx",               "class"),
    ("Libras",      180, None,                         "LibrasMovement.xlsx",      "class"),
    ("Waveform",    108, "fetch_openml:waveform-5000", "waveform.xlsx",            "class"),
    ("Optical",      80, None,                         "optical_recognition.xlsx", "class"),
    ("DryBean",     602, None,                         "Dry_Bean_Dataset.xlsx",    "class"),
    ("SteelPlates", 198, None,                         "steel_plates.xlsx",        "class"),
    ("GasSensor",   270, "fetch_openml:gas-drift",     "gas_sensor.xlsx",          "class"),
    ("Satimage",    146, "fetch_openml:satimage",      "satimage.xlsx",            "class"),
]


# Parsers for targets stored in several columns, keyed by uci_id.
# Each parser receives the full ds.data.targets DataFrame and returns
# a 1-D array of raw labels.

def _parse_steelplates_target(y_df: pd.DataFrame) -> np.ndarray:
    """Reconstruct the SteelPlates class label from its seven one-hot columns."""
    expected_cols = ['Pastry', 'Z_Scratch', 'K_Scratch', 'Stains',
                     'Dirtiness', 'Bumps', 'Other_Faults']
    # all seven one-hot columns must be present
    missing = [c for c in expected_cols if c not in y_df.columns]
    if missing:
        print(f"  [warn] SteelPlates: missing expected one-hot columns: {missing}")
        print(f"         Available: {list(y_df.columns)}")
        print(f"         Falling back to argmax over all columns.")
        return y_df.values.argmax(axis=1).astype(int)

    # fixed column order keeps the class indices stable
    one_hot = y_df[expected_cols].values
    labels = one_hot.argmax(axis=1).astype(int)

    # each row must contain exactly one active column
    row_sums = one_hot.sum(axis=1)
    n_bad = int(((row_sums != 1)).sum())
    if n_bad > 0:
        print(f"  [warn] SteelPlates: {n_bad} rows do not have exactly one "
              f"active fault column (argmax still applied).")

    return labels


_MULTICOLUMN_PARSERS: dict = {
    198: _parse_steelplates_target,
}


# Parsers for single-column targets, keyed by uci_id.
# Each parser receives the selected target column and returns raw labels.
_CUSTOM_TARGET_PARSERS: dict = {
}


# Helpers

def _resolve_ucimlrepo_target(uci_id: int, y_df: pd.DataFrame) -> np.ndarray:
    """Select or reconstruct the class labels from a ucimlrepo target DataFrame.

    Order of precedence:
      1. multicolumn parser (_MULTICOLUMN_PARSERS), e.g. one-hot targets;
      2. explicit column in UCIMLREPO_TARGET_COL;
      3. the only column of a single-column DataFrame;
      4. the last column of a multi-column DataFrame;
      5. an optional single-column parser applied to the selected column.
    """
    # 1. Multicolumn parser (uses the full DataFrame).
    if uci_id in _MULTICOLUMN_PARSERS:
        return _MULTICOLUMN_PARSERS[uci_id](y_df)

    # 2-4. Column selection.
    if uci_id in UCIMLREPO_TARGET_COL:
        col = UCIMLREPO_TARGET_COL[uci_id]
        if col in y_df.columns:
            series = y_df[col]
        else:
            print(f"  [warn] ucimlrepo target column '{col}' not found for "
                  f"id={uci_id}; available: {list(y_df.columns)}. "
                  f"Falling back to last column.")
            series = y_df.iloc[:, -1]
    elif y_df.shape[1] == 1:
        series = y_df.iloc[:, 0]
    else:
        series = y_df.iloc[:, -1]

    # 5. Optional single-column parser.
    if uci_id in _CUSTOM_TARGET_PARSERS:
        return _CUSTOM_TARGET_PARSERS[uci_id](series)

    return series.values


def _encode_labels(y) -> np.ndarray:
    """
    Encode labels to contiguous integers starting from 0.

    Handles:
      - String labels (e.g. 'Iris-setosa')
      - OpenML float labels with trailing dot (e.g. '1.', '2.')
      - Non-contiguous integer codes (e.g. Satimage: {1,2,3,4,5,7})
    """
    y_arr = np.asarray(y)

    if not np.issubdtype(y_arr.dtype, np.number):
        # strip trailing dots from OpenML labels such as '1.'
        try:
            cleaned = np.array([str(v).rstrip(".").strip() for v in y_arr])
            y_arr = cleaned.astype(float).astype(int)
        except ValueError:
            pass  # non-numeric labels are encoded by LabelEncoder

    return LabelEncoder().fit_transform(y_arr)


def _drop_small_classes(X, y, min_count: int = 5):
    """Remove classes with fewer than ``min_count`` instances.

    Stratified five-fold cross-validation needs at least five instances per
    class. With min_count=5 this removes two classes of Ecoli (336 -> 332
    instances) and one malformed row of Vehicle (846 -> 845). Labels are
    re-encoded as 0..K-1 afterwards.
    """
    y_arr = np.asarray(y)
    unique, counts = np.unique(y_arr, return_counts=True)
    keep_classes = set(unique[counts >= min_count])
    dropped = [(u, c) for u, c in zip(unique, counts) if c < min_count]
    if dropped:
        dropped_str = ", ".join(f"class={u} (n={c})" for u, c in dropped)
        print(f"    [prune] dropped small classes: {dropped_str}")

    mask = np.isin(y_arr, list(keep_classes))

    if isinstance(X, pd.DataFrame):
        X_clean = X.loc[mask].reset_index(drop=True)
    else:
        X_clean = X[mask]

    # re-encode labels as 0..K-1 after dropping classes
    y_clean = LabelEncoder().fit_transform(y_arr[mask])
    return X_clean, y_clean


# Loading backends

def _load_from_ucimlrepo(uci_id: int):
    """Download dataset using the ucimlrepo package."""
    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError:
        raise ImportError(
            "ucimlrepo not installed. Run: pip install ucimlrepo"
        )
    try:
        ds = fetch_ucirepo(id=uci_id)
    except Exception as e:
        raise ConnectionError(f"ucimlrepo fetch failed for id={uci_id}: {e}")

    X = ds.data.features
    y = _resolve_ucimlrepo_target(uci_id, ds.data.targets)
    return X, y


def _load_from_sklearn(loader_name: str):
    """
    Load dataset from sklearn.datasets.

    Supported formats:
      - Built-in loaders:  'load_wine'
      - OpenML via sklearn: 'fetch_openml:<dataset_name>'
    """
    from sklearn import datasets

    if loader_name.startswith("fetch_openml:"):
        dataset_name = loader_name.split(":", 1)[1]
        ds = datasets.fetch_openml(
            name=dataset_name,
            version=1,
            as_frame=True,
            parser="auto",
        )
        X = ds.data
        y = (ds.target.to_numpy()
             if hasattr(ds.target, "to_numpy")
             else np.asarray(ds.target))
        return X, y

    loader = getattr(datasets, loader_name)
    ds = loader()
    X = pd.DataFrame(
        ds.data,
        columns=[f"f_{i}" for i in range(ds.data.shape[1])]
    )
    y = ds.target
    return X, y


def _load_from_local(filename: str, target_col: str):
    """Load dataset from a local Excel file in BASE_PATH."""
    fp = os.path.join(BASE_PATH, filename)
    if not os.path.exists(fp):
        raise FileNotFoundError(f"Local file not found: {fp}")

    df = pd.read_excel(fp)
    df.columns = df.columns.astype(str)

    if target_col not in df.columns:
        raise KeyError(
            f"Target column '{target_col}' not found in {filename}. "
            f"Available columns: {list(df.columns)}"
        )

    df = df.dropna(subset=[target_col])
    y = df[target_col].values
    X = df.drop(columns=[target_col])
    return X, y


# Public interface

def load_dataset(name: str, uci_id: int, sklearn_loader, local_file: str,
                 target_col: str, apply_pruning: bool = True,
                 min_count: int = 5):
    """Load one dataset.

    Backends are tried in this order: ucimlrepo (unless the id is in
    UCIMLREPO_UNSUPPORTED), scikit-learn or OpenML (if sklearn_loader is
    set), and a local .xlsx file. Labels are encoded as 0..K-1 and, if
    apply_pruning is True, classes with fewer than min_count instances are
    removed.
    """
    errors = []
    X, y = None, None

    # 1. ucimlrepo
    if uci_id not in UCIMLREPO_UNSUPPORTED:
        try:
            X, y = _load_from_ucimlrepo(uci_id)
            y = _encode_labels(y)
            print(f"  [{name}] loaded via ucimlrepo (id={uci_id})")
        except Exception as e:
            errors.append(f"ucimlrepo: {e}")
            X, y = None, None

    # 2. scikit-learn or OpenML
    if X is None and sklearn_loader:
        try:
            X, y = _load_from_sklearn(sklearn_loader)
            y = _encode_labels(y)
            if sklearn_loader.startswith("fetch_openml:"):
                ds_name = sklearn_loader.split(":", 1)[1]
                print(f"  [{name}] loaded via fetch_openml('{ds_name}')")
            else:
                print(f"  [{name}] loaded via sklearn.datasets.{sklearn_loader}")
        except Exception as e:
            errors.append(f"sklearn/OpenML: {e}")
            X, y = None, None

    # 3. local file
    if X is None:
        try:
            X, y = _load_from_local(local_file, target_col)
            y = _encode_labels(y)
            print(f"  [{name}] loaded from local file: {local_file}")
        except Exception as e:
            errors.append(f"local: {e}")
            X, y = None, None

    if X is None:
        raise RuntimeError(
            f"Cannot load '{name}'. All backends failed:\n"
            + "\n".join(f"  - {err}" for err in errors)
            + f"\n\nFix: place '{local_file}' in '{BASE_PATH}/' folder, "
              f"or ensure ucimlrepo/OpenML connectivity."
        )

    # 4. class pruning, applied to every dataset
    if apply_pruning:
        X, y = _drop_small_classes(X, y, min_count=min_count)

    return X, y


def load_all_datasets(apply_pruning: bool = True, min_count: int = 5):
    """Yield (name, X_df, y) for every dataset in DATASET_REGISTRY.

    Datasets that cannot be loaded are skipped with a message.

    Parameters
    ----------
    apply_pruning : bool, default True
        Remove classes with fewer than ``min_count`` instances.
    min_count : int, default 5
        Minimum class size.
    """
    for name, uci_id, sk, lf, tc in DATASET_REGISTRY:
        try:
            X, y = load_dataset(name, uci_id, sk, lf, tc,
                                apply_pruning=apply_pruning,
                                min_count=min_count)
            yield name, X, y
        except RuntimeError as e:
            print(f"  [SKIP] {name}: {e}")


# Command-line check

if __name__ == "__main__":
    print("Testing dataset loader...\n")
    loaded = []
    for name, X, y in load_all_datasets():
        classes = np.unique(y)
        counts  = np.bincount(y)
        ir      = counts.max() / counts.min() if counts.min() > 0 else float("inf")
        c2      = "C2" if X.shape[1] > 30 else "  "
        print(
            f"  {name:15s}: n={len(X):6d}  d={X.shape[1]:4d}  "
            f"K={len(classes):2d}  IR={ir:6.2f}  {c2}"
        )
        loaded.append(name)

    print(f"\nLoaded {len(loaded)}/13 datasets.")
    missing = [r[0] for r in DATASET_REGISTRY if r[0] not in loaded]
    if missing:
        print(f"Missing : {missing}")
    else:
        print("All datasets loaded successfully.")
"""Summary tables written at the end of a complete benchmark run."""

import os, json, glob, time
import pandas as pd
import baselines_q1 as B


def collect(root):
    rows = []
    for p in glob.glob(os.path.join(root, "results", "*", "*", "*.json")):
        r = json.load(open(p))
        rows.append({k: v for k, v in r.items() if k not in ("y_true", "y_pred", "proba", "selector_calls",
                                                            "selected_calibration_names", "traceback")})
    return pd.DataFrame(rows)


def stability(root, df):
    out = []
    ok = df[df.status == "OK"]
    for (m, ds, c, arm, k), g in ok.groupby(["method", "dataset", "classifier", "arm", "k_requested"], dropna=False):
        if len(g) < 5:
            continue
        names = sorted({n for s in g.selected_refit_names for n in s} | set())
        d = int(g.d.iloc[0])
        allc = {}
        sets = []
        for s in g.sort_values("fold").selected_refit_names:
            sets.append([allc.setdefault(n, len(allc)) for n in s])
        out.append({"method": m, "dataset": ds, "classifier": c, "arm": arm, "k_requested": k,
                    "nogueira_phi_refit": B.nogueira_phi(sets, d)})
    return pd.DataFrame(out)


def write(root):
    df = collect(root)
    if df.empty:
        print("no results yet"); return None
    ts = time.strftime("%Y%m%d-%H%M%S")
    out = os.path.join(root, "summary", f"results_{ts}.xlsx")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    ok = df[df.status == "OK"].copy()
    metrics = ["macro_f1", "accuracy", "mcc", "balanced_accuracy", "k_refit", "k_union_ensemble"]
    per_clf = ok.groupby(["arm", "k_requested", "method", "dataset", "classifier"], dropna=False)[metrics].mean().reset_index()
    per_ds = per_clf.groupby(["arm", "k_requested", "method", "dataset"], dropna=False)[metrics].mean().reset_index()
    status = df.groupby(["method", "dataset", "status"]).size().unstack(fill_value=0).reset_index()
    stab = stability(root, df)
    cells = df.drop(columns=[c for c in ("selected_refit_names",) if c in df], errors="ignore")
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        per_ds.to_excel(w, "dataset_level", index=False)
        per_clf.to_excel(w, "classifier_level", index=False)
        stab.to_excel(w, "stability", index=False)
        status.to_excel(w, "status", index=False)
        cells.astype(str).to_excel(w, "cells", index=False)
    print("written", out)
    return out
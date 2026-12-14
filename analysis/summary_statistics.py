"""Summary statistics of the native-budget comparison and the component ablation.

Reads the per-fold results in results/ and writes four tables:

    aggregate_native.csv      mean scores and mean ranks of the 11 selectors
    friedman_native.csv       Friedman test for each metric
    wilcoxon_holm_native.csv  Wilcoxon signed-rank tests of DC-FJMI against
                              each comparator, Holm-adjusted within each metric
    ablation_native.csv       mean scores and mean subset sizes of A0-A3 and
                              DC-FJMI with uniform class weights

Scores are averaged over the five outer folds within each classifier and then
over the three classifiers, which gives one value per selector and dataset.
Ranks and tests use these dataset-level values (N = 15).
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

METHODS = ["DC-FJMI", "mRMR", "RF-Imp", "CMIM", "ReliefF", "JMI", "MI",
           "FJMIIV", "CIFE", "FJMIUR", "FJMI"]
METRICS = {"accuracy": "Acc", "macro_f1": "MacroF1", "mcc": "MCC",
           "balanced_accuracy": "BA"}


def dataset_level(df, metric):
    """Mean over folds within each classifier, then mean over classifiers."""
    by_clf = df.groupby(["method", "dataset", "classifier"])[metric].mean()
    return by_clf.groupby(["method", "dataset"]).mean().unstack(0)


def holm(p):
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty(len(p))
    running = 0.0
    for i, j in enumerate(order):
        running = max(running, (len(p) - i) * p[j])
        adj[j] = min(1.0, running)
    return adj


def native_comparison(cells):
    agg = pd.DataFrame(index=METHODS)
    fried, wil = [], []
    for metric, label in METRICS.items():
        P = dataset_level(cells, metric)[METHODS]
        assert P.shape[0] == 15 and not P.isna().any().any()
        scale = 1 if metric == "mcc" else 100
        agg[label] = P.mean() * scale
        agg[f"{label}_rank"] = P.rank(axis=1, ascending=False).mean()

        res = friedmanchisquare(*[P[m] for m in METHODS])
        fried.append({"metric": label, "chi2": res.statistic,
                      "df": len(METHODS) - 1, "p": res.pvalue})

        comparators = METHODS[1:]
        diffs = [P["DC-FJMI"] - P[m] for m in comparators]
        p = [wilcoxon(d).pvalue for d in diffs]
        for m, d, pi, ph in zip(comparators, diffs, p, holm(p)):
            wil.append({"metric": label, "comparator": m,
                        "mean_diff": d.mean() * scale,
                        "wins": int((d > 0).sum()), "ties": int((d == 0).sum()),
                        "losses": int((d < 0).sum()),
                        "p": pi, "p_holm": ph, "significant": ph < 0.05})
    return agg, pd.DataFrame(fried), pd.DataFrame(wil)


def ablation(cells):
    out = pd.DataFrame()
    for metric, label in METRICS.items():
        scale = 1 if metric == "mcc" else 100
        out[label] = dataset_level(cells, metric).mean() * scale
    k = cells.groupby(["method", "dataset"])["n_selected"].mean()
    out["n_selected"] = k.groupby("method").mean()
    return out.loc[["A0", "A1", "A2", "A3", "DC-FJMI-uniform"]]


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="summary")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    main_cells = pd.read_csv(os.path.join(args.results, "main_comparison.csv"))
    abl_cells = pd.read_csv(os.path.join(args.results, "ablation.csv"))

    native = main_cells[(main_cells.budget == "native")
                        & (main_cells.status == "OK")]
    agg, fried, wil = native_comparison(native)
    agg.round(4).to_csv(os.path.join(args.out, "aggregate_native.csv"),
                        index_label="method")
    fried.to_csv(os.path.join(args.out, "friedman_native.csv"), index=False)
    wil.to_csv(os.path.join(args.out, "wilcoxon_holm_native.csv"), index=False)

    a3 = native[native.method == "DC-FJMI"].assign(method="A3")
    abl = ablation(pd.concat([abl_cells, a3]))
    abl.round(4).to_csv(os.path.join(args.out, "ablation_native.csv"),
                        index_label="variant")

    pd.set_option("display.width", 160)
    print(agg.round(2).to_string(), end="\n\n")
    print(fried.round(4).to_string(index=False), end="\n\n")
    print(wil.groupby("metric", sort=False)["significant"].sum().to_string(),
          end="\n\n")
    print(abl.round(2).to_string())


if __name__ == "__main__":
    main()

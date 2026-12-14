# DC-FJMI

Code and per-fold results for the article "A Class-Decomposed Fuzzy Joint Mutual Information Framework for Multiclass Feature Selection and Predictive Analytics" (*Decision Analytics Journal*).

DC-FJMI (Class-Decomposed Fuzzy Joint Mutual Information) is a forward greedy feature selector for multiclass data. It scores each candidate feature against one crisp relation per class, combines the class-wise scores with class weights, and compresses the candidate pool by information-weighted feature clustering before the search. The subset size is determined by a strict-improvement stopping rule.

## Repository structure

```
DC-FJMI/
├── src/
│   ├── dc_ref.py            DC-FJMI, reference implementation
│   ├── fast_core.py         DC-FJMI and its variants, implementation used in the experiments
│   ├── fj_ref.py            FJMI, FJMIUR and FJMIIV, reference implementations
│   ├── fast_fj.py           FJMI, FJMIUR and FJMIIV, implementations used in the experiments
│   ├── baselines_q1.py      MI, mRMR, JMI, CMIM, CIFE, ReliefF, RF-Imp; preprocessing and classifiers
│   ├── fast_b.py            greedy and ranking comparators used in the experiments
│   ├── data_loader.py       dataset loading
│   ├── prep_data.py         dataset download and preprocessing
│   ├── runner.py            evaluation of one (method, dataset, outer fold) task
│   ├── driver.py            task scheduling and resumption
│   └── aggregate.py         summary tables of a run
├── run_benchmark.py         command-line entry point
├── splits/
│   └── outer_splits.csv     outer cross-validation splits
├── results/
│   ├── main_comparison.csv  11 selectors, native and matched budgets
│   ├── ablation.csv         component ablation and uniform class weights
│   └── design_variants.csv  DC-FJMI-OvR and DC-FJMI-CorrPool
├── analysis/
│   └── summary_statistics.py
├── requirements.txt
└── LICENSE
```

## Requirements

The experiments were run with Python 3.13.5, numpy 2.3.5, scipy 1.17.0, scikit-learn 1.8.0 and pandas 2.2.3.

```bash
pip install -r requirements.txt
```

## Datasets

The 15 datasets are Dermatology, DryBean, Ecoli, GasSensor, Glass, Libras, lung, Optical, Satimage, SRBCT, SteelPlates, Vehicle, Waveform, Wine and Yeast. They are downloaded on first use from the UCI Machine Learning Repository, OpenML and the scikit-feature repository (`src/prep_data.py`). `run_benchmark.py` stops if the SHA-256 checksum of a preprocessed dataset differs from the one used in the article. Datasets that cannot be downloaded can be placed as local files in `dataset/` (see `src/data_loader.py`).

## Experimental protocol

- Outer evaluation: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. The row indices of every training and test set are listed in `splits/outer_splits.csv` (zero-based, space-separated, in the row order of the preprocessed dataset).
- Feature selection is fitted inside the classification pipeline, so it only sees the training data of each fit.
- Classifiers: KNN, SVM and random forest, tuned by inner stratified cross-validation on macro-F1 and calibrated with sigmoid calibration.
- Random seeds: 42 for the outer splits and the classifiers; 42 + i for feature selection and inner cross-validation in outer fold i (i = 0, ..., 4).
- Budgets: `native` (each selector uses its own subset size: the stopping rule for FJMI, FJMIUR, FJMIIV and DC-FJMI, and floor(d/2) features for the other selectors) and matched budgets of 5, 10 and 15 features.

## Running the experiments

```bash
# short test
python run_benchmark.py --phase core --datasets Wine --methods MI DC-FJMI --run-dir runs/test

# main comparison and design variants
python run_benchmark.py --phase core --run-dir runs/core

# component ablation
python run_benchmark.py --phase ablation --run-dir runs/ablation
```

Each finished cell is stored as a JSON file under `--run-dir`. Running the same command again resumes an interrupted run.

## Results

The files in `results/` contain one row per method, dataset, budget, outer fold and classifier.

| Column | Description |
|---|---|
| `method` | feature selector or variant |
| `dataset` | dataset name |
| `fold` | outer fold, 0 to 4 |
| `classifier` | KNN, SVM or RF |
| `budget` | `native`, or the matched budget `5`, `10` or `15` |
| `status` | `OK`, or `INFEASIBLE` when the selector cannot supply the matched number of features; infeasible rows have no scores |
| `n_selected` | number of features selected in the final fit on the outer training set |
| `accuracy`, `macro_f1`, `mcc`, `balanced_accuracy` | test-set scores of the outer fold |

`ablation.csv` contains A0 (FJMI), A1 (decomposition without compression), A2 (compression without decomposition) and DC-FJMI with uniform class weights. A3 is DC-FJMI itself and is taken from `main_comparison.csv`.

## Reproducing the summary statistics

```bash
python analysis/summary_statistics.py --results results --out summary
```

The script averages the scores over the five outer folds within each classifier and then over the three classifiers, which gives one value per method and dataset. From these values it computes the mean scores and mean ranks of the 11 selectors at native budgets, the Friedman tests, the Wilcoxon signed-rank tests of DC-FJMI against each comparator with Holm adjustment within each metric, and the mean scores and subset sizes of the ablation configurations. It runs in a few seconds and writes `aggregate_native.csv`, `friedman_native.csv`, `wilcoxon_holm_native.csv` and `ablation_native.csv`.

The output agrees with the corresponding tables of the article. The Friedman statistic for accuracy is 39.43 here and 39.45 in the article; the difference comes from two dataset-level scores on GasSensor that differ by about 1e-16 and are therefore treated as a tie or not depending on the order of floating-point summation.

## Citation

If you use this code, please cite the article (reference to be added on publication).

## License

This project is licensed under the MIT License. See `LICENSE`.

# Effects of training data size on rare-earth solvent extraction models

This project implements the study workflows for predicting the log distribution ratio (log D) and measuring feature-attribution stability. 

## Setup

Use Python 3.12 and the dependency versions in `requirements.txt`. Install a compatible OpenMP runtime on macOS if required by XGBoost or LightGBM.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

## Input and execution

Supply the full experimental table as a CSV in its original row order. The expected columns include `logD`, `smiles`, and the 28 numeric experimental and metal fields listed in `ree_scale/features.py`. The smaller table used for the expansion task follows the same schema with `ExtractantSMILES` as its default identifier column. Column names can be set in the experiment configuration. Concentrations and other quantities should already use the units specified for their fields. An `outlier_flag` column is optional.

The feature builder uses the 216 RDKit descriptors and binary radius-2, 2,048-bit Morgan fingerprint specified by Supporting Information Tables S1–S3. It can also read the complete precomputed molecular feature columns. The three input variants are the full matrix, the experimental and metal conditions, and the molecular descriptors plus fingerprint.

```sh
python -m ree_scale --help
python -m ree_scale --input /path/to/full.csv --output /path/to/results \
  --tasks scale sensitivity ablation
python -m ree_scale --input /path/to/full.csv --baseline /path/to/baseline.csv \
  --output /path/to/results --tasks expansion
python -m ree_scale --input /path/to/full.csv --output /path/to/results \
  --tasks kernelshap treeshap
```

Without `--tasks`, the command runs all six workflows. Use `--models` to select a subset and `--jobs` to set the number of training threads. Full-scale training and attribution analysis can take substantial time.

To reuse previously selected iteration counts, pass `--rounds` with a CSV whose columns are `seed`, `model`, `n_train`, `feature_set`, and `rounds`. Recognized feature sets are `combined`, `conditions`, and `structure`. The value is a positive count of boosting rounds or MLP epochs. The model fitter selects counts for omitted fits. This option applies to the full-dataset workflows. XGBoost expansion uses its own validation-based stopping rule.

## Experiment design

- **Learning curves.** Ridge, RBF-SVR, random forest, Extra Trees, XGBoost, LightGBM, CatBoost, and MLP are fitted at 20 nested training sizes. Each of the ten outer seeds fixes an 80/20 split and takes increasingly long prefixes of its training pool. Evaluation reports R², MAE, RMSE, the training–test R² gap, paired R² gains, and relative MAE reduction. The historical single-prefix test protocol is labeled `legacy_ratio` and rounds the test count to the nearest integer, with halves rounded up.
- **Test-size sensitivity.** The fixed full test pool, fixed subsets of 128, 512, and 1,024 records, and the dynamic 80/20 test count `floor(n_train / 4)` use the same trained models. Each outer split provides 200 shared test permutations. The reported percentile bands summarize matched resamples after averaging the outer splits. Stage summaries include the descriptive broken-line breakpoint and the early-versus-late R² gain contrast.
- **Feature comparisons.** The three feature sets are evaluated across the training grid. 
- **Expansion.** Rows in the smaller baseline are matched to the full table by extractant, conditions, and log D. Each of five seeds partitions the matched baseline 60/20/20 into training, validation, and test sets. Additions with known and new extractants are drawn from the remaining rows at equal budgets from 0% to 100%, in 5% steps. The test set stays fixed within the seed. The XGBoost route uses the fixed baseline validation set for early stopping. Other models use their usual fit procedures.
- **Attribution.** Grouped KernelSHAP explains the first 80 test records with eight training-background rows. The 2,048 fingerprint bits form one coalition unit. The kernel enumerates singleton coalitions and their complements and samples a further 200 coalitions by default. Native TreeSHAP explains the first 500 held-out records for XGBoost and CatBoost. Its fingerprint importance sums the per-bit mean absolute contributions.
- **Uncertainty.** Learning and expansion report split means with approximate 95% normal intervals. Overall relative MAE reduction uses a paired delta-method interval. Attribution stability uses top-10 Jaccard overlap and Spearman rank correlation across seed pairs, with the mean and sample standard deviation reported.

The eight model settings are in `ree_scale/models.py`. They follow the original fitting code and the archived Table S4. The historical LightGBM cross-validation enables row bagging, and the final LightGBM fit retains its original default bagging frequency. For Spearman correlation, feature ties use average ranks as specified in the manuscript. The public workflow uses the same fitted MLP for prediction and grouped attribution. The historical grouped attribution run fitted its MLP separately. 


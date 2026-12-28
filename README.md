# Lung Cancer Prediction

A machine learning walkthrough in a Jupyter notebook. It predicts a lung cancer diagnosis from a short lifestyle and symptom survey, using scikit-learn.

The notebook, [`Predicting_Lung_Cancer.ipynb`](Predicting_Lung_Cancer.ipynb), covers the full workflow: loading and cleaning data, exploratory analysis, a leakage-free train/test split, cross-validated model selection with hyperparameter tuning, honest final evaluation, and model interpretation.

> This is a learning project on a small self-reported survey. It is not a clinical tool.

## Dataset

[Lung Cancer survey data on Kaggle](https://www.kaggle.com/datasets/mysarahmadbhat/lung-cancer) (`survey lung cancer.csv`):

- 309 respondents, 33 of them exact duplicates. That leaves 276 unique rows after cleaning.
- 15 features: `GENDER`, `AGE`, and 13 yes/no questions such as smoking, yellow fingers, anxiety, coughing, wheezing and chest pain.
- Target: `LUNG_CANCER` (YES/NO). It is heavily imbalanced: about 86% YES, and only 38 unique NO cases.

You don't need to download anything. On first run the notebook fetches the dataset from Kaggle's public download endpoint and caches it in `data/`, which git ignores. If the download fails, download the file manually from the Kaggle page and save it as `data/survey lung cancer.csv`.

## Getting started

You need [uv](https://docs.astral.sh/uv/). It installs the pinned Python version (3.13) and every dependency from `uv.lock`.

```bash
git clone <this repo>
cd Lung-Cancer-Prediction
uv sync                    # create .venv with the exact locked dependencies
uv run jupyter lab         # open Predicting_Lung_Cancer.ipynb and run all cells
```

To run the whole notebook headless (useful as a check that everything still works):

```bash
uv run jupyter nbconvert --to notebook --execute --inplace Predicting_Lung_Cancer.ipynb
```

If you use VS Code instead, select the `.venv` interpreter as the notebook kernel.

## What the notebook does

1. **Download and cache** the CSV.
2. **Clean and encode** the data:
   - normalise column names (some have trailing spaces);
   - recode the survey's `1 = no / 2 = yes` answers to `0/1`, gender to `male = 1`, and the target to `YES = 1`;
   - drop duplicate rows *before* splitting, so the same row can't appear in both the training and test sets.
3. **Explore** the class balance, the age distribution by diagnosis, and each feature's correlation with the target.
4. **Split** the data 80/20 into training and test sets, stratified by the target. The test set is not touched until the end.
5. **Compare models.** Each candidate is a `Pipeline(StandardScaler, classifier)`, tuned with `GridSearchCV` over 5 stratified folds and optimising ROC-AUC:
   - a `DummyClassifier` baseline;
   - logistic regression;
   - SVM (linear and RBF kernels);
   - random forest.

   Class imbalance is handled with `class_weight="balanced"` instead of resampling.
6. **Evaluate** the chosen model once on the test set: classification report, confusion matrix and ROC curve, plus a discussion of the decision threshold.
7. **Interpret** the model with permutation importance (on the training data, so the test set is used only once) and logistic regression coefficients.
8. **Conclusions and limitations.**

## Results

Cross-validated scores on the training set (5 stratified folds, best hyperparameters for each model):

| Model | CV ROC-AUC (mean ± std) | CV balanced accuracy |
|---|---|---|
| Logistic regression (`alpha=10`) | 0.931 ± 0.024 | 0.790 |
| SVM (RBF, `C=1`, `gamma=0.01`) | 0.925 ± 0.029 | 0.804 |
| Random forest | 0.908 ± 0.035 | 0.754 |
| Dummy baseline | 0.500 | 0.500 |

Best-of-grid CV scores are slightly optimistic, because the same folds both tune and score each model. The held-out test set gives the unbiased check.

The three real models score about the same within cross-validation noise, so the simplest and most interpretable one, **logistic regression**, was chosen. On the held-out test set (56 rows, 8 of them NO) it scored:

- **ROC-AUC:** 0.961
- **Balanced accuracy:** 0.927
- **NO cases:** all 8 caught, at the cost of 7 of 48 cancers being labelled NO. This is the effect of the class weighting at the default 0.5 threshold, and the notebook explains it.

With only 8 NO cases in the test set, these numbers carry wide uncertainty. Read them as agreeing with the cross-validation scores, not as precise estimates.

The model relies most on chronic disease, allergy, fatigue, alcohol consumption and peer pressure. Age and gender add almost nothing. No single feature dominates.

## Limitations

- The dataset is small and imbalanced, so every metric for the NO class has wide uncertainty.
- The survey is self-reported, and how it was collected isn't documented. Cancer prevalence of 86% is far above any real population, so predicted probabilities are not calibrated for real-world use.
- The features are associations, not causes. For example, smoking is barely related to the target in this sample, which says more about the sampling than about lung cancer.

## Changes from the original notebook

The first version of this project used a different dataset that is no longer available. It had several problems that this rewrite fixes:

| Original | Now |
|---|---|
| Data loaded from a private Google Drive path in Colab | Dataset downloaded automatically and cached, with a locked uv environment |
| Features unscaled before the SVM | `StandardScaler` inside a `Pipeline`, fit only on the training folds |
| One unstratified 60/20/20 split for validation | Stratified 5-fold cross-validation, plus a stratified held-out test set |
| `C` and `gamma` fixed by hand; the C sweep scored only training accuracy | `GridSearchCV` tuning, scored on the validation folds |
| Random undersampling, which discarded training rows | `class_weight="balanced"`, which keeps every row |
| No baseline; only accuracy, precision and recall | Dummy baseline, ROC-AUC, balanced accuracy and per-class metrics |
| Four features hand-picked by column number | All features used, with importance measured afterwards |
| Final cell refit the wrong model (`model_test = model_rbf.fit(...)`) | Single chosen model evaluated once on the test set |

## Project layout

```
Predicting_Lung_Cancer.ipynb   the analysis (committed with outputs)
pyproject.toml / uv.lock       dependencies (pandas, numpy, scikit-learn, matplotlib; jupyter for dev)
.python-version                Python 3.13
data/                          cached dataset (git-ignored, created on first run)
```

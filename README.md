# Dry Bean Classification with K-Nearest Neighbors

Classifying 7 varieties of dry beans from 16 shape measurements with KNN, in a leakage-safe scikit-learn pipeline.

## Dataset

Dry Bean Dataset, UCI Machine Learning Repository (donated 9/13/2020). A computer vision system photographed 13,611 grains from 7 registered varieties of dry beans and extracted 16 features from each grain (12 dimensions and 4 shape factors). No missing values.

- Source: https://archive.ics.uci.edu/dataset/602/dry+bean+dataset
- File in this repo: `Dry_Bean_Dataset.csv` (13,611 rows x 17 columns: 16 numeric features + `Class`)
- Classes: DERMASON, SIRA, SEKER, HOROZ, CALI, BARBUNYA, BOMBAY
- Reference: Koklu, M. and Ozkan, I. A. (2020). Multiclass classification of dry beans using computer vision and machine learning techniques. Computers and Electronics in Agriculture, 174, 105507.

## Approach

The notebook works through the project in this order, and each decision is justified in the markdown cells above its code.

1. **Inspection.** Shape 13,611 x 17, dtypes, statistical summary, missing values (none), 68 exact duplicate rows, class balance from DERMASON 26.05% down to BOMBAY 3.84%.
2. **Basic cleaning.** Strip and uppercase the `Class` labels, drop the 68 exact duplicates (13,611 to 13,543 rows), confirm no zero or negative measurements. These rules use no dataset statistics, so they run before the split.
3. **EDA.** Class distribution, per-feature histograms, skewness (Area 2.95, Solidity -2.55), IQR outlier counts overall and per class, standardized feature means per class, and the correlation matrix.
4. **Outliers kept.** 3,004 rows have at least one IQR outlier, but they are concentrated in whole classes (100% of BOMBAY, 45.8% of HOROZ), so they are the shape of those beans rather than recording errors. Removing them would delete a class, so they stay.
5. **Target encoding and split.** LabelEncoder on `Class`, then a stratified 80/20 split (10,834 train / 2,709 test) with `random_state=42`, and a check that class proportions survive the split.
6. **Baselines.** 5-fold stratified cross-validation on the training set only: a most-frequent dummy, KNN with k=5 on raw features, and KNN with k=5 behind a StandardScaler inside a Pipeline.
7. **Hyperparameter tuning.** GridSearchCV over k = 1 to 30, metric in {euclidean, manhattan}, weights in {uniform, distance}, scored by macro F1. The scaler sits inside the pipeline, so it is refitted in every fold.
8. **Test evaluation.** The best pipeline predicts the untouched test set: accuracy, macro F1, per-class classification report.
9. **Error analysis.** Confusion matrix and the most frequent class confusions.
10. **Feature reduction comparison.** The same grid and folds are run again after dropping five features that are derived from or nearly identical to others (ConvexArea, EquivDiameter, Perimeter, Compactness, ShapeFactor3), to see whether 11 features do the same job as 16.

## Results

Cross-validation on the training set (5-fold stratified, mean):

| Model | Accuracy | Macro F1 |
|---|---|---|
| Dummy (most frequent class) | 0.2619 | 0.0593 |
| KNN, k=5, no scaling | 0.7131 | 0.7129 |
| KNN, k=5, StandardScaler | 0.9209 | 0.9339 |
| KNN tuned (k=20, euclidean, distance) | - | 0.9376 |

The grid search was scored on macro F1 only, so the tuned row has no cross-validated accuracy of its own.

Test set, tuned pipeline:

| Metric | Value |
|---|---|
| Accuracy | 0.9184 |
| Macro F1 | 0.9304 |

Per class on the test set:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| BARBUNYA | 0.955 | 0.875 | 0.913 | 265 |
| BOMBAY | 1.000 | 1.000 | 1.000 | 104 |
| CALI | 0.907 | 0.960 | 0.933 | 326 |
| DERMASON | 0.921 | 0.908 | 0.915 | 709 |
| HOROZ | 0.964 | 0.938 | 0.951 | 372 |
| SEKER | 0.929 | 0.941 | 0.935 | 406 |
| SIRA | 0.851 | 0.880 | 0.866 | 527 |

Feature reduction (same grid, same folds):

| Feature set | Best params | CV macro F1 | Test accuracy | Test macro F1 | Total test errors |
|---|---|---|---|---|---|
| All 16 features | k=20, euclidean, distance | 0.9376 | 0.9184 | 0.9304 | 221 |
| 11 features | k=14, euclidean, distance | 0.9384 | 0.9166 | 0.9285 | 226 |

## What the results say

- **Scaling is what makes KNN work here.** Raw features give 0.713 macro F1, standardized features 0.934. Area and ConvexArea are in the tens of thousands while ShapeFactor2 is around 0.0017, so unscaled distances are decided by the large columns alone.
- **Outliers are class structure, not noise.** Every BOMBAY grain is an IQR outlier on some feature, and BOMBAY is also the class the model gets perfectly right.
- **Tuning adds little.** 0.934 to 0.938 macro F1 is inside the fold-to-fold spread.
- **The remaining errors are DERMASON and SIRA.** SIRA has the lowest F1 (0.866), and DERMASON to SIRA plus SIRA to DERMASON account for 95 of the 221 test errors.
- **Dropping redundant features does not help.** 11 features score the same as 16 within noise, so the full set is kept.

## Files

```
.
├── knn_class.ipynb          # the full analysis, with outputs
├── Dry_Bean_Dataset.csv     # the UCI dataset
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook knn_class.ipynb
```

Then run all cells. The notebook takes a few minutes end to end, most of it in the grid search over 120 parameter combinations with 5 folds.

Note: the data-loading cell reads the CSV from an absolute path on the machine the notebook was written on (`C:\Users\hp\Desktop\ML03\Dry_Bean_Dataset.csv`). Change that path to `Dry_Bean_Dataset.csv` to run it from the repository folder.

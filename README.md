# Diabetes Onset Prediction with a Decision Tree Classifier

Predicts whether a patient has diabetes using a `scikit-learn`
`DecisionTreeClassifier` trained on the Pima Indians Diabetes dataset.

## Dataset

`data/Pima-Diabetes.csv` — 768 patients, 8 clinical features plus a binary
class label:

| # | Feature |
|---|---------|
| 1 | Number of times pregnant |
| 2 | Plasma glucose concentration (2h oral glucose tolerance test) |
| 3 | Diastolic blood pressure (mm Hg) |
| 4 | Triceps skin fold thickness (mm) |
| 5 | 2-Hour serum insulin (mu U/ml) |
| 6 | Body mass index (BMI) |
| 7 | Diabetes pedigree function |
| 8 | Age (years) |
| — | Class variable (0 = no diabetes, 1 = diabetes) — target |

> **Note on naming.** The original coursework assignment specified the
> `Vehicle` dataset for this exercise, but the notebook that was actually
> produced analyzes the Pima Indians Diabetes dataset instead. That mismatch
> is preserved here (not silently corrected) since every step of the
> analysis — data cleaning, correlation heatmap, feature importance — is
> built around the diabetes features.

## Method

1. Load the CSV (no header row) and assign descriptive column names.
2. Basic data audit: `isnull()`, `describe()`, `dtypes`, `nunique()`, class
   balance (500 negative / 268 positive).
3. Replace clinically-impossible zeros (e.g. `BMI = 0`, `blood pressure = 0`)
   with the column median.
4. Correlation heatmap and pairplot to visualize feature relationships and
   class separability.
5. Train/test split (80/20).
6. Fit `DecisionTreeClassifier(criterion='entropy', max_features=4, max_depth=5)`.
7. Evaluate with a confusion matrix, classification report and accuracy
   score.
8. Sweep `max_depth` from 3 to 9 and plot training vs. test accuracy to find
   the best depth.
9. Inspect `feature_importances_` to rank predictors.
10. Refit using only the top features (glucose, BMI, diabetes pedigree
    function, age).
11. Export the trained tree as a diagram (Graphviz / pydotplus).

## Results

- Test accuracy with the initial model (`max_depth=5`, `max_features=4`):
  **0.77**.
- Sweeping `max_depth` shows training accuracy increasing monotonically
  while test accuracy peaks around `max_depth = 5` and then falls off —
  classic overfitting past that point.
- Feature importance ranking: **glucose concentration** and **BMI**
  dominate, followed by diabetes pedigree function and age. This matches
  the correlation heatmap, where glucose and BMI have the strongest
  correlation with the diabetes class label.
- A tree trained on just the 4 most important features reaches comparable
  accuracy to the 8-feature model, confirming that most of the predictive
  power is concentrated in a small subset of the clinical measurements.

The rendered decision tree is available in `assets/classifierFinal.png`
and `assets/classifierFinal.pdf`.

## Files

```
pima-diabetes-classification-tree/
├── diabetes_classification_tree.ipynb
├── data/Pima-Diabetes.csv
├── assets/classifierFinal.png
├── assets/classifierFinal.pdf
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook diabetes_classification_tree.ipynb
```

<!-- ## Notes on this cleanup

- The feature-importance chart originally used the third-party
  `yellowbrick` visualization library. It has been re-implemented with a
  plain `matplotlib` bar chart so the project only depends on
  scikit-learn/matplotlib; the underlying `feature_importances_` numbers
  and ranking are unchanged.
- `d = B` in the data-cleaning step does not create a copy — `d` and `B`
  point to the same DataFrame, so the zero-value cleanup mutates `B` as
  well. This is the original notebook's behaviour and has been documented
  inline rather than changed. -->

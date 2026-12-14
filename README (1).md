# Multi-Model Ensemble for Noisy Data Classification

Machine Learning – Complex Computing Problem (CLO 2).
Pipeline for a noisy real-world dataset (Titanic survival): preprocessing, Decision Tree / Naive Bayes / SVM, Bagging and AdaBoost, and a noise-robustness analysis.

## Contents
| File | Description |
|---|---|
| `ML_Assignment_Noisy_Ensemble.ipynb` | Full notebook: code, comments, visualizations |
| `Report_ML_Assignment.pdf` | Short report (preprocessing, comparison, conclusion) |
| `figures/` | Saved plots (confusion matrices, CV comparison, overfitting curves, noise experiment) |
| `data/` | Put `titanic.csv` here (see `data/README.txt`) |
| `requirements.txt` | Python dependencies |

## How to run
```bash
pip install -r requirements.txt
cp data/titanic.csv .          # notebook reads ./titanic.csv
jupyter notebook ML_Assignment_Noisy_Ensemble.ipynb
```
If `titanic.csv` is missing, the notebook tries seaborn, then OpenML, then falls back to a synthetic Titanic-style noisy dataset (the first cell prints which source was used).

## Methods in short
- **Preprocessing:** median/most-frequent imputation, outlier winsorizing (1.5 x IQR), standardization, one-hot encoding, `SelectKBest` (k = 8), all inside a scikit-learn `Pipeline` (no leakage).
- **Models:** Decision Tree (unpruned and pruned), Gaussian Naive Bayes, RBF SVM (default and tuned), evaluated with stratified 5-fold CV (nested CV for tuned models).
- **Ensembles:** Bagging (full and pruned trees), AdaBoost.
- **Metrics:** accuracy, precision, recall, F1, confusion matrices, plus a label-noise robustness experiment.

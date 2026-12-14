# Multi-Model Ensemble for Noisy Data Classification

Machine Learning - Complex Computing Problem .
A pipeline for a noisy real-world dataset (Titanic survival): preprocessing, Decision Tree / Naive Bayes / SVM, Bagging and AdaBoost, plus a noise-robustness analysis.

## Contents
| File | Description |
|---|---|
| `ML_Assignment_Noisy_Ensemble.ipynb` | Full notebook: code, comments, visualizations |
| `Report_ML_Assignment.pdf` | Short report (preprocessing, comparison, conclusion) |
| `figures/` | Saved plots (confusion matrices, CV comparison, overfitting curves, noise experiment) |
| `data/` | Put `titanic.csv` here |
| `requirements.txt` | Python dependencies |

## How to run
```bash
pip install -r requirements.txt
cp data/titanic.csv .
jupyter notebook ML_Assignment_Noisy_Ensemble.ipynb
```

## Methods in short
- **Preprocessing:** imputation, outlier winsorizing (1.5 x IQR), standardization, one-hot encoding, SelectKBest (k = 8), all inside a scikit-learn Pipeline (no data leakage).
- **Models:** Decision Tree (unpruned and pruned), Gaussian Naive Bayes, RBF SVM (default and tuned), evaluated with stratified 5-fold cross-validation.
- **Ensembles:** Bagging (full and pruned trees) and AdaBoost.
- **Metrics:** accuracy, precision, recall, F1, confusion matrices, and a label-noise robustness experiment.

## Author
M.hassan - Roll No.24f-ai-065 - Course machine learning - Section A2

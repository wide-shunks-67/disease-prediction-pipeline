# Disease Prediction Pipeline

A scikit-learn classification exercise comparing a Decision Tree and an RBF-kernel SVM on the included patient dataset. The pipeline uses separate numeric and categorical preprocessing, stratified splitting, and recall alongside other classification metrics.

This is a learning project using a small tabular dataset. It is **not a medical device** and must not be used to diagnose, triage, or make care decisions.

## Workflow

1. Load `patient_data.csv`.
2. Split the features and target with a stratified 70/30 split.
3. Fit median imputation and scaling for numeric columns, and most-frequent imputation plus one-hot encoding for categorical columns, using the training split.
4. Train a depth-limited Decision Tree and a class-weighted RBF SVM.
5. Print accuracy, precision, recall, F1, and confusion matrices for the held-out split.

The current README previously reported the following results from one fixed split. They have not been independently rerun in this review:

| Model | Accuracy | Recall | Precision | F1 |
|---|---:|---:|---:|---:|
| SVM | 81.3% | 90.5% | 67.4% | 0.77 |
| Decision Tree | 71.7% | 74.3% | 57.4% | 0.65 |

These values are a single-split demonstration, not evidence of clinical performance. The repository should document the dataset source and license, and use repeated or external evaluation before making broader performance claims.

## Run locally

```bash
git clone https://github.com/wide-shunks-67/disease-prediction-pipeline.git
cd disease-prediction-pipeline
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
pip install -r requirements.txt
python MAIN.py
```

The script expects `patient_data.csv` in the repository root. It prints the metrics and confusion matrices to the terminal.

## Stack

Python · pandas · NumPy · scikit-learn


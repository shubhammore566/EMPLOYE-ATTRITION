# Attrition Intelligence — Streamlit Edition (v2)

A Streamlit app that takes **any CSV dataset**, automatically figures out what kind
of machine-learning problem it is, and trains a full model zoo to find (and explain)
the best-performing algorithm.

## What it does with any dataset you upload

1. **Checks the target column you pick** (or auto-guesses one):
   - **No target selected, or the column can't be used as a label** → the dataset
     is treated as **unsupervised**. The app shows a clear message explaining why
     supervised training can't run, and offers an optional **KMeans clustering**
     exploration instead (elbow chart, silhouette score, PCA cluster scatter,
     cluster profile table).
   - **Target is text or a small set of discrete values** → **Classification**.
     Trains 13 classifiers (Logistic Regression, Decision Tree, Random Forest,
     Extra Trees, Gradient Boosting, AdaBoost, XGBoost, LightGBM, SVM, KNN, Naive
     Bayes, MLP Neural Network, LDA), handling both binary and multi-class targets.
   - **Target is continuous numeric** (e.g. price, income, score) → **Regression**.
     Trains 12 regressors (Linear/Ridge Regression, Decision Tree, Random Forest,
     Extra Trees, Gradient Boosting, AdaBoost, XGBoost, LightGBM, SVR, KNN, MLP).
   - An **id-like column** (e.g. row IDs, near-unique integers) is automatically
     rejected as a target with an explanation, rather than silently misused.

2. **Ranks every model** on your chosen metric and highlights the top one in a
   "Most suitable algorithm for this dataset" banner, with a short plain-English
   note on *why* that family of model tends to win (e.g. "boosted trees usually do
   well on structured tabular data").

3. **Dashboard tabs:**
   - **Leaderboard** — every model ranked, color-graded table, failures listed
   - **Choose a model** — inspect any model's confusion matrix / ROC curve (classification)
     or predicted-vs-actual / residuals (regression)
   - **Comparison charts** — accuracy/F1/R² bars, ROC-AUC or error-metric ranking,
     cross-validation stability, feature importance

## Run it locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Then open the URL Streamlit prints (usually http://localhost:8501).

## How to use
1. Upload a CSV from the sidebar, or tick **Use sample dataset** (IBM HR Attrition).
2. Pick the **target/label column** — the app auto-suggests one if it finds a
   plausible candidate. If your data has no label, choose
   **"— No target column (unsupervised) —"** at the top of the list.
3. Click **Analyze dataset**.
4. The app tells you which task type it detected (Classification / Regression /
   Unsupervised) and, for supervised data, which algorithm performed best and why.
5. Explore the Leaderboard, per-model output, and comparison charts.

## Notes
- Categorical feature columns are auto-encoded; classification targets (binary or
  multi-class) are auto-mapped to integer classes.
- Constant columns and unique-identifier columns are automatically dropped from
  the feature set / rejected as targets.
- Results are cached per (dataset, target, test-size) so switching tabs or the
  "choose model" dropdown doesn't retrigger training.
- The unsupervised branch never guesses a fake target — it's explicit about not
  training a supervised model on unlabeled data.

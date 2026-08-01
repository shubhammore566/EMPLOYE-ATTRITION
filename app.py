"""
Attrition Intelligence — Streamlit Edition (v2)
Upload ANY CSV. The app checks whether it has a usable label column.
  • Label present  -> auto-detects Classification or Regression, trains a full
                       model zoo, ranks by accuracy/score, explains the winner.
  • No label found -> tells you clearly it looks unsupervised, and offers an
                       optional KMeans clustering exploration instead of guessing.
"""
import re
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    AdaBoostClassifier, AdaBoostRegressor,
    ExtraTreesClassifier, ExtraTreesRegressor,
)
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix,
    r2_score, mean_absolute_error, mean_squared_error
)
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor

import io
import base64
import contextlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay, classification_report, precision_recall_curve, auc as _auc,
)
from sklearn.tree import plot_tree

RANDOM_STATE = 42
NO_TARGET_OPTION = "— No target column (unsupervised) —"

# ============================================================
# PAGE CONFIG + STYLE
# ============================================================
st.set_page_config(
    page_title="Attrition Intelligence",
    page_icon="🛫",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
:root{
  --navy-900:#0f1c2e; --navy-800:#16273f; --amber:#e3a857; --teal:#4fd1c5; --rose:#e2637a; --green:#6fcf97;
}
.stApp { background: radial-gradient(ellipse 1200px 600px at 15% -10%, rgba(227,168,87,0.06), transparent), #0a1420; }
h1, h2, h3 { font-family: 'Georgia', serif !important; color: #f4f2ec !important; }
p, div, span, label { color: #c9d2df; }
.metric-card {
  background: linear-gradient(180deg, #16273f, #0f1c2e);
  border: 1px solid #2a3f5c; border-radius: 12px; padding: 18px 22px;
}
.champion-banner{
  border:1px solid rgba(227,168,87,0.4);
  background: linear-gradient(135deg, rgba(227,168,87,0.12), rgba(15,28,46,0.3));
  border-radius:14px; padding:24px 28px; margin-bottom: 18px;
}
.task-banner{
  border:1px solid rgba(79,209,197,0.4);
  background: linear-gradient(135deg, rgba(79,209,197,0.10), rgba(15,28,46,0.3));
  border-radius:14px; padding:16px 22px; margin-bottom: 14px;
}
.warn-banner{
  border:1px solid rgba(226,99,122,0.45);
  background: linear-gradient(135deg, rgba(226,99,122,0.12), rgba(15,28,46,0.3));
  border-radius:14px; padding:22px 26px; margin-bottom: 18px;
}
[data-testid="stMetricValue"] { color: #e3a857 !important; font-family: 'Courier New', monospace; }
[data-testid="stMetricLabel"] { color: #8fa0b8 !important; }
.stDataFrame { border-radius: 10px; overflow: hidden; }
section[data-testid="stSidebar"] { background: #0f1c2e; border-right: 1px solid #2a3f5c; }
</style>
""", unsafe_allow_html=True)

PALETTE = ['#e3a857','#4fd1c5','#e2637a','#6fcf97','#8b9fd6','#f0c98a','#7fd4e8',
           '#d68fd6','#c9a876','#5db8e8','#e89bb0','#9fd68f','#c9b96f','#8fb8d6']

# ============================================================
# MODEL ZOOS
# ============================================================
CLS_ZOO = {
    "Logistic Regression": (LogisticRegression(max_iter=2000, random_state=RANDOM_STATE), True),
    "Decision Tree": (DecisionTreeClassifier(random_state=RANDOM_STATE, max_depth=6), False),
    "Random Forest": (RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE), False),
    "Extra Trees": (ExtraTreesClassifier(n_estimators=300, random_state=RANDOM_STATE), False),
    "Gradient Boosting": (GradientBoostingClassifier(random_state=RANDOM_STATE), False),
    "AdaBoost": (AdaBoostClassifier(random_state=RANDOM_STATE, n_estimators=200), False),
    "XGBoost": (XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss",
                               n_estimators=300, max_depth=4, learning_rate=0.05, verbosity=0), False),
    "LightGBM": (LGBMClassifier(random_state=RANDOM_STATE, n_estimators=300, verbosity=-1), False),
    "Support Vector Machine (SVM)": (SVC(probability=True, random_state=RANDOM_STATE), True),
    "K-Nearest Neighbors": (KNeighborsClassifier(n_neighbors=9), True),
    "Naive Bayes": (GaussianNB(), True),
    "Neural Network (MLP)": (MLPClassifier(random_state=RANDOM_STATE, max_iter=800, hidden_layer_sizes=(64, 32)), True),
    "Linear Discriminant Analysis": (LinearDiscriminantAnalysis(), True),
}

REG_ZOO = {
    "Linear Regression": (LinearRegression(), True),
    "Ridge Regression": (Ridge(random_state=RANDOM_STATE), True),
    "Decision Tree": (DecisionTreeRegressor(random_state=RANDOM_STATE, max_depth=6), False),
    "Random Forest": (RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE), False),
    "Extra Trees": (ExtraTreesRegressor(n_estimators=300, random_state=RANDOM_STATE), False),
    "Gradient Boosting": (GradientBoostingRegressor(random_state=RANDOM_STATE), False),
    "AdaBoost": (AdaBoostRegressor(random_state=RANDOM_STATE, n_estimators=200), False),
    "XGBoost": (XGBRegressor(random_state=RANDOM_STATE, n_estimators=300, max_depth=4, learning_rate=0.05, verbosity=0), False),
    "LightGBM": (LGBMRegressor(random_state=RANDOM_STATE, n_estimators=300, verbosity=-1), False),
    "Support Vector Regression (SVR)": (SVR(), True),
    "K-Nearest Neighbors": (KNeighborsRegressor(n_neighbors=9), True),
    "Neural Network (MLP)": (MLPRegressor(random_state=RANDOM_STATE, max_iter=800, hidden_layer_sizes=(64, 32)), True),
}

MODEL_NOTES = {
    "Logistic Regression": "a linear model — works well when classes are close to linearly separable.",
    "Linear Regression": "a linear model — captures straight-line relationships between features and the target.",
    "Ridge Regression": "linear regression with regularization — resists overfitting on correlated features.",
    "Decision Tree": "a single rule-based tree — easy to interpret but prone to overfitting alone.",
    "Random Forest": "an ensemble of trees — usually a strong, low-effort baseline on tabular data.",
    "Extra Trees": "randomized tree ensemble — often reduces variance further than Random Forest.",
    "Gradient Boosting": "sequential boosted trees — strong on structured/tabular data with complex patterns.",
    "AdaBoost": "boosting that reweights hard examples — sensitive to noisy data.",
    "XGBoost": "an optimized gradient-boosted tree library — frequently a top performer on tabular data.",
    "LightGBM": "a fast, leaf-wise gradient boosting method — scales well to larger tabular datasets.",
    "Support Vector Machine (SVM)": "finds a max-margin boundary — strong with clear class separation, needs scaling.",
    "Support Vector Regression (SVR)": "margin-based regression — good on smaller, well-scaled datasets.",
    "K-Nearest Neighbors": "predicts from nearby points — simple, sensitive to feature scale and noise.",
    "Naive Bayes": "assumes feature independence — fast baseline, weaker with correlated features.",
    "Neural Network (MLP)": "a small feed-forward network — can capture non-linear patterns, needs more data.",
    "Linear Discriminant Analysis": "projects classes to maximize separation — strong when classes are roughly Gaussian.",
}

# ============================================================
# NOTEBOOK CODE GENERATOR
# (mirrors the structure of Task1_DecisionTree_Model_Evaluation.ipynb,
#  but swaps in the actual model/imports that won on THIS dataset)
# ============================================================
import json as _json

# import line + constructor text, kept 1:1 with CLS_ZOO / REG_ZOO above
MODEL_CODE = {
    "Logistic Regression": ("from sklearn.linear_model import LogisticRegression",
                             "LogisticRegression(max_iter=2000, random_state=42)"),
    "Linear Regression": ("from sklearn.linear_model import LinearRegression",
                           "LinearRegression()"),
    "Ridge Regression": ("from sklearn.linear_model import Ridge",
                          "Ridge(random_state=42)"),
    "Decision Tree": ("from sklearn.tree import DecisionTreeClassifier" ,
                       "DecisionTreeClassifier(random_state=42, max_depth=6)"),
    "Random Forest": ("from sklearn.ensemble import RandomForestClassifier",
                       "RandomForestClassifier(n_estimators=300, random_state=42)"),
    "Extra Trees": ("from sklearn.ensemble import ExtraTreesClassifier",
                     "ExtraTreesClassifier(n_estimators=300, random_state=42)"),
    "Gradient Boosting": ("from sklearn.ensemble import GradientBoostingClassifier",
                           "GradientBoostingClassifier(random_state=42)"),
    "AdaBoost": ("from sklearn.ensemble import AdaBoostClassifier",
                 "AdaBoostClassifier(random_state=42, n_estimators=200)"),
    "XGBoost": ("from xgboost import XGBClassifier",
                'XGBClassifier(random_state=42, eval_metric="logloss", n_estimators=300, max_depth=4, learning_rate=0.05, verbosity=0)'),
    "LightGBM": ("from lightgbm import LGBMClassifier",
                 "LGBMClassifier(random_state=42, n_estimators=300, verbosity=-1)"),
    "Support Vector Machine (SVM)": ("from sklearn.svm import SVC",
                                      "SVC(probability=True, random_state=42)"),
    "K-Nearest Neighbors": ("from sklearn.neighbors import KNeighborsClassifier",
                             "KNeighborsClassifier(n_neighbors=9)"),
    "Naive Bayes": ("from sklearn.naive_bayes import GaussianNB", "GaussianNB()"),
    "Neural Network (MLP)": ("from sklearn.neural_network import MLPClassifier",
                              "MLPClassifier(random_state=42, max_iter=800, hidden_layer_sizes=(64, 32))"),
    "Linear Discriminant Analysis": ("from sklearn.discriminant_analysis import LinearDiscriminantAnalysis",
                                      "LinearDiscriminantAnalysis()"),
}
# regression variants that share a display name with a classification model
REG_MODEL_CODE_OVERRIDES = {
    "Decision Tree": ("from sklearn.tree import DecisionTreeRegressor", "DecisionTreeRegressor(random_state=42, max_depth=6)"),
    "Random Forest": ("from sklearn.ensemble import RandomForestRegressor", "RandomForestRegressor(n_estimators=300, random_state=42)"),
    "Extra Trees": ("from sklearn.ensemble import ExtraTreesRegressor", "ExtraTreesRegressor(n_estimators=300, random_state=42)"),
    "Gradient Boosting": ("from sklearn.ensemble import GradientBoostingRegressor", "GradientBoostingRegressor(random_state=42)"),
    "AdaBoost": ("from sklearn.ensemble import AdaBoostRegressor", "AdaBoostRegressor(random_state=42, n_estimators=200)"),
    "XGBoost": ("from xgboost import XGBRegressor", "XGBRegressor(random_state=42, n_estimators=300, max_depth=4, learning_rate=0.05, verbosity=0)"),
    "LightGBM": ("from lightgbm import LGBMRegressor", "LGBMRegressor(random_state=42, n_estimators=300, verbosity=-1)"),
    "Support Vector Regression (SVR)": ("from sklearn.svm import SVR", "SVR()"),
    "K-Nearest Neighbors": ("from sklearn.neighbors import KNeighborsRegressor", "KNeighborsRegressor(n_neighbors=9)"),
    "Neural Network (MLP)": ("from sklearn.neural_network import MLPRegressor", "MLPRegressor(random_state=42, max_iter=800, hidden_layer_sizes=(64, 32))"),
}

TREE_BASED = {"Decision Tree", "Random Forest", "Extra Trees", "Gradient Boosting", "AdaBoost", "XGBoost", "LightGBM"}
COEF_BASED = {"Logistic Regression", "Linear Regression", "Ridge Regression"}
NEEDS_SCALE_CLS = {"Logistic Regression", "Support Vector Machine (SVM)", "K-Nearest Neighbors", "Naive Bayes",
                    "Neural Network (MLP)", "Linear Discriminant Analysis"}
NEEDS_SCALE_REG = {"Linear Regression", "Ridge Regression", "Support Vector Regression (SVR)",
                    "K-Nearest Neighbors", "Neural Network (MLP)"}


def _md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.split("\n")}


def _code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.split("\n")}


# short variable-name prefixes for each model, used inside the comparison notebook
MODEL_ABBR = {
    "Logistic Regression": "lr", "Linear Regression": "linreg", "Ridge Regression": "ridge",
    "Decision Tree": "dt", "Random Forest": "rf", "Extra Trees": "et",
    "Gradient Boosting": "gb", "AdaBoost": "ada", "XGBoost": "xgb", "LightGBM": "lgbm",
    "Support Vector Machine (SVM)": "svm", "Support Vector Regression (SVR)": "svr",
    "K-Nearest Neighbors": "knn", "Naive Bayes": "nb", "Neural Network (MLP)": "mlp",
    "Linear Discriminant Analysis": "lda",
}


def _code_out(text, outputs, ec):
    """Same as _code() but with real, already-executed outputs + an execution_count number."""
    return {"cell_type": "code", "execution_count": ec, "metadata": {}, "outputs": outputs, "source": text.split("\n")}


def _fig_output(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
    plt.close(fig)
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("ascii")
    return {"output_type": "display_data", "data": {"image/png": b64, "text/plain": ["<Figure>"]}, "metadata": {}}


def _stream_output(text):
    return {"output_type": "stream", "name": "stdout", "text": text if text.endswith("\n") else text + "\n"}


def _result_output(text, ec):
    return {"output_type": "execute_result", "execution_count": ec,
            "data": {"text/plain": text.split("\n")}, "metadata": {}}


# real constructors matching MODEL_CODE / REG_MODEL_CODE_OVERRIDES 1:1, using classes already imported above
CLS_CTOR = {
    "Logistic Regression": lambda: LogisticRegression(max_iter=2000, random_state=42),
    "Decision Tree": lambda: DecisionTreeClassifier(random_state=42, max_depth=6),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=300, random_state=42),
    "Extra Trees": lambda: ExtraTreesClassifier(n_estimators=300, random_state=42),
    "Gradient Boosting": lambda: GradientBoostingClassifier(random_state=42),
    "AdaBoost": lambda: AdaBoostClassifier(random_state=42, n_estimators=200),
    "XGBoost": lambda: XGBClassifier(random_state=42, eval_metric="logloss", n_estimators=300, max_depth=4, learning_rate=0.05, verbosity=0),
    "LightGBM": lambda: LGBMClassifier(random_state=42, n_estimators=300, verbosity=-1),
    "Support Vector Machine (SVM)": lambda: SVC(probability=True, random_state=42),
    "K-Nearest Neighbors": lambda: KNeighborsClassifier(n_neighbors=9),
    "Naive Bayes": lambda: GaussianNB(),
    "Neural Network (MLP)": lambda: MLPClassifier(random_state=42, max_iter=800, hidden_layer_sizes=(64, 32)),
    "Linear Discriminant Analysis": lambda: LinearDiscriminantAnalysis(),
}
REG_CTOR = {
    "Linear Regression": lambda: LinearRegression(),
    "Ridge Regression": lambda: Ridge(random_state=42),
    "Decision Tree": lambda: DecisionTreeRegressor(random_state=42, max_depth=6),
    "Random Forest": lambda: RandomForestRegressor(n_estimators=300, random_state=42),
    "Extra Trees": lambda: ExtraTreesRegressor(n_estimators=300, random_state=42),
    "Gradient Boosting": lambda: GradientBoostingRegressor(random_state=42),
    "AdaBoost": lambda: AdaBoostRegressor(random_state=42, n_estimators=200),
    "XGBoost": lambda: XGBRegressor(random_state=42, n_estimators=300, max_depth=4, learning_rate=0.05, verbosity=0),
    "LightGBM": lambda: LGBMRegressor(random_state=42, n_estimators=300, verbosity=-1),
    "Support Vector Regression (SVR)": lambda: SVR(),
    "K-Nearest Neighbors": lambda: KNeighborsRegressor(n_neighbors=9),
    "Neural Network (MLP)": lambda: MLPRegressor(random_state=42, max_iter=800, hidden_layer_sizes=(64, 32)),
}


def generate_executed_notebook(df, model_name, task_type, target_col, test_size):
    """Same look as generate_comparison_notebook(1 model), but every code cell is
    ACTUALLY run on the real uploaded dataset first, and the real printed numbers /
    real plot images are embedded as outputs — like a notebook someone already ran."""
    is_cls = task_type == "classification"
    import_line, ctor_text = (MODEL_CODE[model_name] if is_cls
                               else REG_MODEL_CODE_OVERRIDES.get(model_name, MODEL_CODE.get(model_name, ("", ""))))
    needs_scale = model_name in (NEEDS_SCALE_CLS if is_cls else NEEDS_SCALE_REG)
    is_tree_viz = is_cls and model_name == "Decision Tree"
    has_importance = model_name in TREE_BASED
    has_coef = model_name in COEF_BASED
    ec = [0]  # running execution_count counter

    def nxt():
        ec[0] += 1
        return ec[0]

    cells = []
    cells.append(_md(f"# {target_col} Prediction using {model_name}\n"
                      f"{model_name}\n\n"
                      f"Objective: Build a predictive {'classification' if is_cls else 'regression'} model for "
                      f"**{target_col}** and evaluate it with standard metrics — run on your actual uploaded data."))
    cells.append(_md("### Learning Objectives\nExploratory Data Analysis (EDA)  \nData Preprocessing & Label Encoding  \n"
                      f"Train/Test Split  \n{model_name}  \n" +
                      ("Confusion Matrix, Accuracy, Precision, Recall, F1 Score  \nClassification Report  \n"
                       "ROC Curve & ROC-AUC Score  \nPrecision-Recall Curve  \nFeature Importance"
                       if is_cls else "R2 Score, MAE, RMSE  \nPredicted vs Actual  \nFeature Importance")))

    # ---- 1. Imports (no output) ----
    cells.append(_md("## 1. Import Libraries"))
    import_lines = ["import numpy as np", "import pandas as pd", "import matplotlib.pyplot as plt", "import seaborn as sns", ""]
    import_lines += ["from sklearn.model_selection import train_test_split"]
    import_lines += ["from sklearn.preprocessing import LabelEncoder, StandardScaler"] if needs_scale else ["from sklearn.preprocessing import LabelEncoder"]
    import_lines += [import_line if not is_tree_viz else "from sklearn.tree import DecisionTreeClassifier, plot_tree"]
    import_lines += ["from sklearn.metrics import (\n    confusion_matrix, ConfusionMatrixDisplay,\n"
                      "    accuracy_score, precision_score, recall_score,\n    f1_score, classification_report,\n"
                      "    roc_curve, roc_auc_score,\n    precision_recall_curve, auc\n)"] if is_cls else \
                     ["from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error"]
    cells.append(_code("\n".join(import_lines)))

    # ---- real preprocessing on the ACTUAL dataframe, mirroring what the app does ----
    work = df.copy()
    n_rows = len(work)
    drop_cols = []
    for c in work.columns:
        if c == target_col:
            continue
        nun = work[c].nunique(dropna=False)
        if nun <= 1 or nun / max(n_rows, 1) > 0.9:
            drop_cols.append(c)

    # ---- 2. Upload Dataset -> real df.head() ----
    cells.append(_md("## 2. Upload Dataset"))
    with contextlib.redirect_stdout(io.StringIO()):
        pass
    n1 = nxt()
    cells.append(_code_out(
        "filename = \"your_dataset.csv\"  # <-- change this to your CSV filename/path\n\n"
        "df = pd.read_csv(filename)\ndf.head()",
        [_result_output(repr(df.head()), n1)], n1
    ))

    # ---- 3. Data Understanding -> real info/describe/null/dup ----
    n2 = nxt()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print(df.shape)
        df.info()
        print(df.isnull().sum().to_string())
        print("Duplicate rows:", df.duplicated().sum())
    cells.append(_md("## 3. Data Understanding"))
    cells.append(_code_out(
        "df.shape\ndf.info()\ndf.describe(include='all')\ndf.isnull().sum()\ndf.duplicated().sum()",
        [_stream_output(buf.getvalue())], n2
    ))

    # ---- 4. Basic EDA -> real countplot / histplot ----
    cells.append(_md("## 4. Basic EDA"))
    n3 = nxt()
    fig = plt.figure(figsize=(5, 4))
    if is_cls:
        sns.countplot(data=df, x=target_col)
        code_txt = f"plt.figure(figsize=(5,4))\nsns.countplot(data=df, x='{target_col}')\nplt.title('{target_col} Distribution')\nplt.show()"
    else:
        sns.histplot(data=df, x=target_col, kde=True)
        code_txt = f"plt.figure(figsize=(5,4))\nsns.histplot(data=df, x='{target_col}', kde=True)\nplt.title('{target_col} Distribution')\nplt.show()"
    plt.title(f"{target_col} Distribution")
    cells.append(_code_out(code_txt, [_fig_output(fig)], n3))

    # ---- 5. Drop Unnecessary Columns -> real dropped list ----
    cells.append(_md("## 5. Drop Unnecessary Columns\nConstant columns and ID-like columns (near-unique per row) carry no predictive value."))
    n4 = nxt()
    work = work.drop(columns=drop_cols)
    cells.append(_code_out(
        "n = len(df)\ndrop_cols = []\n"
        f"for c in df.columns:\n    if c == '{target_col}':\n        continue\n"
        "    nun = df[c].nunique(dropna=False)\n"
        "    if nun <= 1 or nun / max(n, 1) > 0.9:\n        drop_cols.append(c)\n"
        "df = df.drop(columns=drop_cols)\nprint('Dropped:', drop_cols)",
        [_stream_output(f"Dropped: {drop_cols}")], n4
    ))

    # ---- 6. Label Encoding -> real encoded df.head() ----
    cells.append(_md("## 6. Label Encoding"))
    encoded = work.copy()
    encoders = {}
    for col in encoded.select_dtypes(include="object").columns:
        le = LabelEncoder()
        encoded[col] = le.fit_transform(encoded[col].astype(str))
        encoders[col] = le
    n5 = nxt()
    cells.append(_code_out(
        "encoder = LabelEncoder()\n\nfor col in df.select_dtypes(include='object').columns:\n"
        "    df[col] = encoder.fit_transform(df[col].astype(str))\n\ndf.head()",
        [_result_output(repr(encoded.head()), n5)], n5
    ))

    # ---- 7. Split -> real shapes ----
    cells.append(_md("## 7. Split Features and Target"))
    X = encoded.drop(columns=[target_col])
    y_raw = encoded[target_col]
    if is_cls:
        y_le = LabelEncoder()
        y = pd.Series(y_le.fit_transform(y_raw.astype(str)), index=encoded.index)
        strat = y if y.value_counts().min() >= 2 else None
    else:
        y = pd.to_numeric(y_raw, errors="coerce")
        strat = None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=strat)
    n6 = nxt()
    strat_comment = "\n# stratify=y keeps the same class ratio in both train and test sets" if is_cls else ""
    strat_arg = ", stratify=y" if is_cls else ""
    cells.append(_code_out(
        f"X = df.drop('{target_col}', axis=1)\ny = df['{target_col}']\n{strat_comment}\n"
        f"X_train, X_test, y_train, y_test = train_test_split(\n"
        f"    X, y, test_size={test_size}, random_state=42{strat_arg})\n\n"
        "print('Train shape:', X_train.shape)\nprint('Test shape:', X_test.shape)",
        [_stream_output(f"Train shape: {X_train.shape}\nTest shape: {X_test.shape}")], n6
    ))

    if needs_scale:
        scaler = StandardScaler()
        X_train_m = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns, index=X_train.index)
        X_test_m = pd.DataFrame(scaler.transform(X_test), columns=X.columns, index=X_test.index)
    else:
        X_train_m, X_test_m = X_train, X_test

    # ---- Task 1: Train the model (real fit, no visible output — matches the reference PDF) ----
    cells.append(_md(f"## Task 1: {model_name} Model"))
    cells.append(_md(f"### 1.1 Train {model_name}"))
    ctor = (CLS_CTOR if is_cls else REG_CTOR)[model_name]
    model = ctor()
    train_lines = []
    if needs_scale:
        train_lines += [f"# {model_name} is sensitive to feature scale, so we standardize",
                         "# features before training (tree-based models don't need this)",
                         "scaler = StandardScaler()", "X_train_scaled = scaler.fit_transform(X_train)",
                         "X_test_scaled = scaler.transform(X_test)", ""]
        xtr_name, xte_name = "X_train_scaled", "X_test_scaled"
    else:
        xtr_name, xte_name = "X_train", "X_test"
    train_lines += [f"model = {ctor_text}", "model.fit(X_train, y_train)".replace("X_train", xtr_name),
                     "", f"y_pred = model.predict({xte_name})"]
    if is_cls:
        train_lines.append(f"y_prob = model.predict_proba({xte_name})[:, 1]" if hasattr(model, "predict_proba")
                            else "y_prob = None  # this model has no predict_proba")
    model.fit(X_train_m, y_train)
    y_pred = model.predict(X_test_m)
    y_prob = model.predict_proba(X_test_m)[:, 1] if (is_cls and hasattr(model, "predict_proba")) else None
    cells.append(_code(("\n".join(train_lines))))  # training itself: no printed output, matches reference

    if is_cls:
        cells.append(_md("### 1.2 Confusion Matrix"))
        n7 = nxt()
        fig = plt.figure(figsize=(5, 4.5))
        cm = confusion_matrix(y_test, y_pred)
        ConfusionMatrixDisplay(cm).plot(ax=plt.gca())
        plt.title(f"{model_name} - Confusion Matrix")
        cells.append(_code_out(
            f"cm = confusion_matrix(y_test, y_pred)\nConfusionMatrixDisplay(cm).plot()\n"
            f"plt.title('{model_name} - Confusion Matrix')\nplt.show()",
            [_fig_output(fig)], n7
        ))

        cells.append(_md("### 1.3 Accuracy, Precision, Recall, F1 Score"))
        avg = "binary" if len(set(y_test)) == 2 else "weighted"
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average=avg, zero_division=0)
        rec = recall_score(y_test, y_pred, average=avg, zero_division=0)
        f1 = f1_score(y_test, y_pred, average=avg, zero_division=0)
        n8 = nxt()
        cells.append(_code_out(
            "accuracy = accuracy_score(y_test, y_pred)\nprecision = precision_score(y_test, y_pred)\n"
            "recall = recall_score(y_test, y_pred)\nf1 = f1_score(y_test, y_pred)\n\n"
            "print('Accuracy :', accuracy)\nprint('Precision:', precision)\nprint('Recall   :', recall)\nprint('F1 Score :', f1)",
            [_stream_output(f"Accuracy : {acc}\nPrecision: {prec}\nRecall   : {rec}\nF1 Score : {f1}")], n8
        ))

        cells.append(_md("### 1.4 Classification Report"))
        n9 = nxt()
        report_txt = classification_report(y_test, y_pred)
        cells.append(_code_out("print(classification_report(y_test, y_pred))", [_stream_output(report_txt)], n9))

        cells.append(_md("### 1.5 ROC Curve & ROC-AUC"))
        n10 = nxt()
        if y_prob is not None and len(set(y_test)) == 2:
            fpr, tpr, _thr = roc_curve(y_test, y_prob)
            roc = roc_auc_score(y_test, y_prob)
            fig = plt.figure(figsize=(6, 5))
            plt.plot(fpr, tpr, label=f"AUC={roc:.3f}")
            plt.plot([0, 1], [0, 1], "--")
            plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
            plt.title(f"{model_name} - ROC Curve"); plt.legend()
            outs = [_fig_output(fig), _stream_output(f"ROC-AUC: {roc}")]
        else:
            outs = [_stream_output("This model/target has no binary predict_proba — ROC/AUC needs class probabilities.")]
        cells.append(_code_out(
            "fpr, tpr, thr = roc_curve(y_test, y_prob)\nroc_auc = roc_auc_score(y_test, y_prob)\n\n"
            "plt.figure(figsize=(6,5))\nplt.plot(fpr, tpr, label=f'AUC={roc_auc:.3f}')\nplt.plot([0,1],[0,1],'--')\n"
            f"plt.xlabel('False Positive Rate')\nplt.ylabel('True Positive Rate')\nplt.title('{model_name} - ROC Curve')\n"
            "plt.legend()\nplt.show()\n\nprint('ROC-AUC:', roc_auc)",
            outs, n10
        ))

        cells.append(_md("### 1.6 Precision-Recall Curve"))
        n11 = nxt()
        if y_prob is not None and len(set(y_test)) == 2:
            prec_c, rec_c, _t = precision_recall_curve(y_test, y_prob)
            pr_auc = _auc(rec_c, prec_c)
            fig = plt.figure(figsize=(6, 5))
            plt.plot(rec_c, prec_c, label=f"PR AUC={pr_auc:.3f}")
            plt.xlabel("Recall"); plt.ylabel("Precision")
            plt.title(f"{model_name} - Precision-Recall Curve"); plt.legend()
            outs = [_fig_output(fig), _stream_output(f"PR AUC: {pr_auc}")]
        else:
            outs = [_stream_output("Needs class probabilities — not available for this model/target.")]
        cells.append(_code_out(
            "precision, recall, thr = precision_recall_curve(y_test, y_prob)\npr_auc = auc(recall, precision)\n\n"
            "plt.figure(figsize=(6,5))\nplt.plot(recall, precision, label=f'PR AUC={pr_auc:.3f}')\n"
            f"plt.xlabel('Recall')\nplt.ylabel('Precision')\nplt.title('{model_name} - Precision-Recall Curve')\n"
            "plt.legend()\nplt.show()\n\nprint('PR AUC:', pr_auc)",
            outs, n11
        ))

        sub = 7
        if has_importance or has_coef:
            cells.append(_md(f"### 1.{sub} " + ("Feature Importance" if has_importance else
                              f"Feature Importance (Model Coefficients)\n{model_name} has no built-in `feature_importances_`; "
                              "the magnitude/sign of each coefficient shows how strongly a feature pushes the prediction.")))
            n12 = nxt()
            if has_importance:
                fi = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
                title = "Top Feature Importance"
                code_txt = ("fi = pd.Series(model.feature_importances_, index=X.columns)\nfi = fi.sort_values(ascending=False)\n\n"
                             f"plt.figure(figsize=(8,6))\nfi.head(15).plot(kind='barh')\nplt.title('{model_name} - {title}')\nplt.show()\n\nfi.head(15)")
            else:
                coef_arr = model.coef_.ravel() if hasattr(model.coef_, "ravel") else model.coef_
                fi = pd.Series(coef_arr, index=X.columns)
                fi = fi.reindex(fi.abs().sort_values(ascending=False).index)
                title = "Top Feature Coefficients"
                code_txt = ("fi = pd.Series(model.coef_.ravel(), index=X.columns)\nfi = fi.reindex(fi.abs().sort_values(ascending=False).index)\n\n"
                             f"plt.figure(figsize=(8,6))\nfi.head(15).plot(kind='barh')\nplt.title('{model_name} - {title}')\nplt.show()\n\nfi.head(15)")
            fig = plt.figure(figsize=(8, 6))
            fi.head(15).plot(kind="barh")
            plt.title(f"{model_name} - {title}")
            cells.append(_code_out(code_txt, [_fig_output(fig), _result_output(repr(fi.head(15)), n12)], n12))
            sub += 1

        if is_tree_viz:
            cells.append(_md(f"### 1.{sub} Decision Tree Visualization"))
            n13 = nxt()
            fig = plt.figure(figsize=(18, 10))
            plot_tree(model, feature_names=list(X.columns), class_names=[str(c) for c in sorted(set(y))], filled=True, fontsize=8)
            cells.append(_code_out(
                "plt.figure(figsize=(18,10))\nplot_tree(model, feature_names=X.columns, "
                "class_names=[str(c) for c in sorted(y.unique())], filled=True, fontsize=8)\nplt.show()",
                [_fig_output(fig)], n13
            ))
    else:
        cells.append(_md("### 1.2 R2 Score, MAE, RMSE"))
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = mean_squared_error(y_test, y_pred) ** 0.5
        n8 = nxt()
        cells.append(_code_out(
            "r2 = r2_score(y_test, y_pred)\nmae = mean_absolute_error(y_test, y_pred)\nrmse = mean_squared_error(y_test, y_pred) ** 0.5\n\n"
            "print('R2 Score:', r2)\nprint('MAE     :', mae)\nprint('RMSE    :', rmse)",
            [_stream_output(f"R2 Score: {r2}\nMAE     : {mae}\nRMSE    : {rmse}")], n8
        ))
        cells.append(_md("### 1.3 Predicted vs Actual"))
        n9 = nxt()
        fig = plt.figure(figsize=(6, 5))
        plt.scatter(y_test, y_pred, alpha=0.5)
        lo, hi = min(y_test), max(y_test)
        plt.plot([lo, hi], [lo, hi], "--", color="orange")
        plt.xlabel("Actual"); plt.ylabel("Predicted"); plt.title(f"{model_name} - Predicted vs Actual")
        cells.append(_code_out(
            "plt.figure(figsize=(6,5))\nplt.scatter(y_test, y_pred, alpha=0.5)\n"
            "lo, hi = min(y_test), max(y_test)\nplt.plot([lo,hi],[lo,hi],'--', color='orange')\n"
            f"plt.xlabel('Actual'); plt.ylabel('Predicted'); plt.title('{model_name} - Predicted vs Actual')\nplt.show()",
            [_fig_output(fig)], n9
        ))
        if has_importance or has_coef:
            cells.append(_md("### 1.4 Feature Importance"))
            n10 = nxt()
            if has_importance:
                fi = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
                code_txt = ("fi = pd.Series(model.feature_importances_, index=X.columns)\nfi = fi.sort_values(ascending=False)\n\n"
                             f"plt.figure(figsize=(8,6))\nfi.head(15).plot(kind='barh')\nplt.title('{model_name} - Top Feature Importance')\nplt.show()\n\nfi.head(15)")
            else:
                coef_arr = model.coef_.ravel() if hasattr(model.coef_, "ravel") else model.coef_
                fi = pd.Series(coef_arr, index=X.columns)
                fi = fi.reindex(fi.abs().sort_values(ascending=False).index)
                code_txt = ("fi = pd.Series(model.coef_.ravel(), index=X.columns)\nfi = fi.reindex(fi.abs().sort_values(ascending=False).index)\n\n"
                             f"plt.figure(figsize=(8,6))\nfi.head(15).plot(kind='barh')\nplt.title('{model_name} - Top Coefficients (|weight|)')\nplt.show()\n\nfi.head(15)")
            fig = plt.figure(figsize=(8, 6))
            fi.head(15).plot(kind="barh")
            plt.title(f"{model_name} - Top Feature Importance")
            cells.append(_code_out(code_txt, [_fig_output(fig), _result_output(repr(fi.head(15)), n10)], n10))

    cells.append(_md(
        "## Conclusion\n"
        f"- **{model_name}** was evaluated on a real held-out test split (test_size={test_size}) of your uploaded data, "
        f"targeting **{target_col}**.\n"
        "- Every number and plot above was actually computed when this file was generated — nothing here is a blank template.\n"
        "- Re-run any cell in Jupyter/Colab (after re-uploading the CSV) to reproduce or extend these results."
    ))

    notebook = {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    return _json.dumps(notebook, indent=1)


def generate_comparison_notebook(top_models, task_type, target_col, test_size):
    """Build ONE notebook comparing several models side by side, mirroring the
    structure of FSDS_Employee_Attrition_ModelComparison.pdf: shared preprocessing,
    one Task-N section per model, a combined ROC comparison, and a final metrics table."""
    is_cls = task_type == "classification"
    n = len(top_models)
    abbr_used, abbr_map = set(), {}
    for name in top_models:
        base = MODEL_ABBR.get(name, re.sub(r"[^a-z0-9]", "", name.lower())[:5] or "m")
        cand, i = base, 2
        while cand in abbr_used:
            cand = f"{base}{i}"; i += 1
        abbr_used.add(cand)
        abbr_map[name] = cand

    cells = []
    model_list_str = " | ".join(top_models)
    cells.append(_md(f"# {target_col} Prediction - Comparative Model Study\n"
                      f"{model_list_str}\n\n"
                      f"Objective: Build a predictive model for **{target_col}** using {n} supervised "
                      f"{'classification' if is_cls else 'regression'} algorithms (the top {n} on the app's leaderboard), "
                      f"evaluate each with standard metrics, and compare their performance"
                      f"{' using ROC curves.' if is_cls else '.'}"))

    tasks_lines = [f"Task {i+1}: Run {name} and study the results" for i, name in enumerate(top_models)]
    if is_cls:
        tasks_lines.append(f"Task {n+1}: Plot ROC Curves for all {n} models and compare")
    cells.append(_md("### Tasks Covered\n" + "\n".join(tasks_lines)))

    learn_obj = ["Exploratory Data Analysis (EDA)", "Data Preprocessing & Label Encoding", "Train/Test Split"]
    learn_obj += [f"{name} Classifier" if is_cls else f"{name} Model" for name in top_models]
    if is_cls:
        learn_obj += ["Confusion Matrix, Accuracy, Precision, Recall, F1 Score", "Classification Report",
                       "ROC Curve & ROC-AUC Score (individual + combined comparison)",
                       "Precision-Recall Curve", "Feature Importance", "Side-by-side Model Comparison"]
        if "Decision Tree" in top_models:
            learn_obj.append("Decision Tree Visualization")
    else:
        learn_obj += ["R2 Score, MAE, RMSE", "Predicted vs Actual", "Feature Importance", "Side-by-side Model Comparison"]
    cells.append(_md("### Learning Objectives\n" + "\n".join(learn_obj)))

    # ---- 1. imports ----
    cells.append(_md("## 1. Import Libraries"))
    import_lines = ["# Core libraries for data handling and visualization",
                     "import numpy as np", "import pandas as pd", "import matplotlib.pyplot as plt",
                     "import seaborn as sns", "",
                     "# Preprocessing and model selection",
                     "from sklearn.model_selection import train_test_split",
                     "from sklearn.preprocessing import LabelEncoder, StandardScaler", ""]
    import_lines.append(f"# The {n} model(s) being compared in this study")
    seen_imports = set()
    for i, name in enumerate(top_models, start=1):
        imp, _ctor = (MODEL_CODE[name] if is_cls else REG_MODEL_CODE_OVERRIDES.get(name, MODEL_CODE.get(name, ("", ""))))
        if name == "Decision Tree" and is_cls:
            imp = "from sklearn.tree import DecisionTreeClassifier, plot_tree"
        if imp and imp not in seen_imports:
            import_lines.append(f"{imp}  # Task {i}")
            seen_imports.add(imp)
    import_lines += ["", "# Evaluation metrics"]
    if is_cls:
        import_lines.append("from sklearn.metrics import (\n    confusion_matrix, ConfusionMatrixDisplay,\n"
                             "    accuracy_score, precision_score, recall_score,\n    f1_score, classification_report,\n"
                             "    roc_curve, roc_auc_score,\n    precision_recall_curve, auc\n)")
    else:
        import_lines.append("from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error")
    import_lines.append("sns.set_style('whitegrid')")
    cells.append(_code("\n".join(import_lines)))

    # ---- 2-4 shared preprocessing (matches reference notebook wording) ----
    cells.append(_md("## 2. Upload Dataset"))
    cells.append(_code("# For local Jupyter Notebook: place the CSV file in the same folder as this\n"
                        "# notebook (or give the full path below), then just read it directly.\n"
                        "# In Google Colab, use files.upload() instead.\n\n"
                        "filename = \"your_dataset.csv\"  # <-- change this to your CSV filename/path\n\n"
                        "df = pd.read_csv(filename)\ndf.head()"))

    cells.append(_md("## 3. Data Understanding"))
    cells.append(_code("# Basic shape, datatypes, summary statistics, missing values and duplicate check\n"
                        "df.shape\ndf.info()\ndf.describe(include='all')\ndf.isnull().sum()\ndf.duplicated().sum()"))

    cells.append(_md("## 4. Basic EDA"))
    if is_cls:
        cells.append(_code(f"# {target_col} is our target variable — check class distribution first,\n"
                            "# this matters because such datasets are usually imbalanced\n"
                            f"plt.figure(figsize=(5,4))\nsns.countplot(data=df, x='{target_col}')\n"
                            f"plt.title('{target_col} Distribution')\nplt.show()"))
    else:
        cells.append(_code(f"plt.figure(figsize=(5,4))\nsns.histplot(data=df, x='{target_col}', kde=True)\n"
                            f"plt.title('{target_col} Distribution')\nplt.show()"))

    cells.append(_md("## 5. Drop Unnecessary Columns\n"
                      "These columns are either constant across all rows or unique identifiers, so they carry no predictive value."))
    cells.append(_code(
        "n = len(df)\ndrop_cols = []\n"
        f"for c in df.columns:\n    if c == '{target_col}':\n        continue\n"
        "    nun = df[c].nunique(dropna=False)\n"
        "    if nun <= 1 or nun / max(n, 1) > 0.9:\n        drop_cols.append(c)\n"
        "df = df.drop(columns=drop_cols)\nprint('Dropped:', drop_cols)"
    ))

    cells.append(_md("## 6. Label Encoding\nAll models here need numeric input, so categorical/text columns are label encoded."))
    cells.append(_code("encoder = LabelEncoder()\n\nfor col in df.select_dtypes(include='object').columns:\n"
                        "    df[col] = encoder.fit_transform(df[col])\n\ndf.head()"))

    cells.append(_md("## 7. Split Features and Target"))
    strat_comment = "\n# stratify=y keeps the same class ratio in both train and test sets" if is_cls else ""
    strat_arg = ", stratify=y" if is_cls else ""
    cells.append(_code(f"X = df.drop('{target_col}', axis=1)\ny = df['{target_col}']\n{strat_comment}\n"
                        f"X_train, X_test, y_train, y_test = train_test_split(\n"
                        f"    X, y, test_size={test_size}, random_state=42{strat_arg})\n\n"
                        "print('Train shape:', X_train.shape)\nprint('Test shape:', X_test.shape)"))

    NEEDS_SCALE = NEEDS_SCALE_CLS if is_cls else NEEDS_SCALE_REG
    TREE_VIZ_OK = is_cls  # tree plotting demo only wired up for classification here

    # ---- one Task section per model ----
    for i, name in enumerate(top_models, start=1):
        p = abbr_map[name]
        _imp, ctor_text = (MODEL_CODE[name] if is_cls else REG_MODEL_CODE_OVERRIDES.get(name, MODEL_CODE.get(name, ("", ""))))
        needs_scale = name in NEEDS_SCALE
        has_importance = name in TREE_BASED
        has_coef = name in COEF_BASED
        is_tree = name == "Decision Tree"

        cells.append(_md(f"## Task {i}: {name} Model"))
        cells.append(_md(f"### {i}.1 Train {name}"))
        train_lines = []
        if needs_scale:
            train_lines += [f"# {name} is sensitive to feature scale, so we standardize",
                             "# features before training (tree-based models don't need this)",
                             "scaler = StandardScaler()",
                             "X_train_scaled = scaler.fit_transform(X_train)",
                             "X_test_scaled = scaler.transform(X_test)", ""]
            xtr, xte = "X_train_scaled", "X_test_scaled"
        else:
            xtr, xte = "X_train", "X_test"
        train_lines += [f"{p}_model = {ctor_text}", f"{p}_model.fit({xtr}, y_train)", "",
                         f"{p}_pred = {p}_model.predict({xte})"]
        if is_cls:
            train_lines.append(f"{p}_prob = {p}_model.predict_proba({xte})[:, 1]")
        cells.append(_code("\n".join(train_lines)))

        if is_cls:
            cells.append(_md(f"### {i}.2 Confusion Matrix"))
            cells.append(_code(f"cm_{p} = confusion_matrix(y_test, {p}_pred)\nConfusionMatrixDisplay(cm_{p}).plot()\n"
                                f"plt.title('{name} - Confusion Matrix')\nplt.show()"))

            cells.append(_md(f"### {i}.3 Accuracy, Precision, Recall, F1 Score"))
            cells.append(_code(
                f"{p}_accuracy = accuracy_score(y_test, {p}_pred)\n{p}_precision = precision_score(y_test, {p}_pred)\n"
                f"{p}_recall = recall_score(y_test, {p}_pred)\n{p}_f1 = f1_score(y_test, {p}_pred)\n\n"
                f"print('Accuracy :', {p}_accuracy)\nprint('Precision:', {p}_precision)\n"
                f"print('Recall   :', {p}_recall)\nprint('F1 Score :', {p}_f1)"
            ))

            cells.append(_md(f"### {i}.4 Classification Report"))
            cells.append(_code(f"print(classification_report(y_test, {p}_pred))"))

            cells.append(_md(f"### {i}.5 ROC Curve & ROC-AUC"))
            cells.append(_code(
                f"{p}_fpr, {p}_tpr, {p}_thr = roc_curve(y_test, {p}_prob)\n{p}_roc_auc = roc_auc_score(y_test, {p}_prob)\n\n"
                "plt.figure(figsize=(6,5))\n"
                f"plt.plot({p}_fpr, {p}_tpr, label=f'AUC={{{p}_roc_auc:.3f}}')\n"
                "plt.plot([0,1],[0,1],'--')\nplt.xlabel('False Positive Rate')\nplt.ylabel('True Positive Rate')\n"
                f"plt.title('{name} - ROC Curve')\nplt.legend()\nplt.show()\n\nprint('ROC-AUC:', {p}_roc_auc)"
            ))

            cells.append(_md(f"### {i}.6 Precision-Recall Curve"))
            cells.append(_code(
                f"{p}_prec_curve, {p}_rec_curve, _ = precision_recall_curve(y_test, {p}_prob)\n"
                f"{p}_pr_auc = auc({p}_rec_curve, {p}_prec_curve)\n\n"
                "plt.figure(figsize=(6,5))\n"
                f"plt.plot({p}_rec_curve, {p}_prec_curve, label=f'PR AUC={{{p}_pr_auc:.3f}}')\n"
                f"plt.xlabel('Recall')\nplt.ylabel('Precision')\nplt.title('{name} - Precision-Recall Curve')\n"
                f"plt.legend()\nplt.show()\n\nprint('PR AUC:', {p}_pr_auc)"
            ))

            sub = 7
            if has_importance:
                cells.append(_md(f"### {i}.{sub} Feature Importance"))
                cells.append(_code(
                    f"{p}_fi = pd.Series({p}_model.feature_importances_, index=X.columns)\n{p}_fi = {p}_fi.sort_values(ascending=False)\n\n"
                    f"plt.figure(figsize=(8,6))\n{p}_fi.head(15).plot(kind='barh')\nplt.title('{name} - Top Feature Importance')\nplt.show()\n\n{p}_fi.head(15)"
                ))
                sub += 1
            elif has_coef:
                cells.append(_md(f"### {i}.{sub} Feature Importance (Model Coefficients)\n"
                                  f"{name} has no built-in `feature_importances_`; the magnitude/sign of each coefficient shows "
                                  "how strongly (and in which direction) a feature pushes the prediction."))
                cells.append(_code(
                    f"{p}_fi = pd.Series({p}_model.coef_[0], index=X.columns)\n"
                    f"{p}_fi = {p}_fi.reindex({p}_fi.abs().sort_values(ascending=False).index)\n\n"
                    f"plt.figure(figsize=(8,6))\n{p}_fi.head(15).plot(kind='barh')\nplt.title('{name} - Top Feature Coefficients')\nplt.show()\n\n{p}_fi.head(15)"
                ))
                sub += 1
            if is_tree:
                cells.append(_md(f"### {i}.{sub} Decision Tree Visualization"))
                cells.append(_code(
                    f"plt.figure(figsize=(18,10))\nplot_tree({p}_model,\n          feature_names=X.columns,\n"
                    "          class_names=[str(c) for c in sorted(y.unique())],\n          filled=True,\n          fontsize=8)\nplt.show()\n"
                    "# Each box shows the splitting feature/threshold, the Gini impurity,\n"
                    "# the number of samples, and the predicted class at that node."
                ))
        else:
            cells.append(_md(f"### {i}.2 R2 Score, MAE, RMSE"))
            cells.append(_code(
                f"{p}_r2 = r2_score(y_test, {p}_pred)\n{p}_mae = mean_absolute_error(y_test, {p}_pred)\n"
                f"{p}_rmse = mean_squared_error(y_test, {p}_pred) ** 0.5\n\n"
                f"print('R2 Score:', {p}_r2)\nprint('MAE     :', {p}_mae)\nprint('RMSE    :', {p}_rmse)"
            ))
            cells.append(_md(f"### {i}.3 Predicted vs Actual"))
            cells.append(_code(
                f"plt.figure(figsize=(6,5))\nplt.scatter(y_test, {p}_pred, alpha=0.5)\n"
                "lo, hi = min(y_test), max(y_test)\nplt.plot([lo,hi],[lo,hi],'--', color='orange')\n"
                f"plt.xlabel('Actual'); plt.ylabel('Predicted'); plt.title('{name} - Predicted vs Actual')\nplt.show()"
            ))
            sub = 4
            if has_importance or has_coef:
                cells.append(_md(f"### {i}.{sub} Feature Importance"))
                if has_importance:
                    cells.append(_code(
                        f"{p}_fi = pd.Series({p}_model.feature_importances_, index=X.columns)\n{p}_fi = {p}_fi.sort_values(ascending=False)\n\n"
                        f"plt.figure(figsize=(8,6))\n{p}_fi.head(15).plot(kind='barh')\nplt.title('{name} - Top Feature Importance')\nplt.show()\n\n{p}_fi.head(15)"
                    ))
                else:
                    cells.append(_code(
                        f"{p}_fi = pd.Series({p}_model.coef_.ravel(), index=X.columns)\n"
                        f"{p}_fi = {p}_fi.reindex({p}_fi.abs().sort_values(ascending=False).index)\n\n"
                        f"plt.figure(figsize=(8,6))\n{p}_fi.head(15).plot(kind='barh')\nplt.title('{name} - Top Coefficients (|weight|)')\nplt.show()\n\n{p}_fi.head(15)"
                    ))

    # ---- combined comparison (only meaningful when comparing more than one model) ----
    if n > 1:
        if is_cls:
            cells.append(_md(f"## Task {n+1}: ROC Curve Comparison - All {n} Models\n"
                              "Plotting every ROC curve on one graph makes it easy to visually compare how well each model "
                              "distinguishes the classes across every threshold. The curve closest to the top-left corner "
                              "(highest AUC) is the best-performing model overall."))
            plot_lines = ["plt.figure(figsize=(7,6))", ""]
            for name in top_models:
                p = abbr_map[name]
                plot_lines.append(f"plt.plot({p}_fpr, {p}_tpr, label=f'{name} (AUC={{{p}_roc_auc:.3f}})')")
            plot_lines += ["plt.plot([0,1],[0,1],'--',color='gray',label='Random Guess (AUC=0.5)')", "",
                            "plt.xlabel('False Positive Rate')", "plt.ylabel('True Positive Rate')",
                            f"plt.title('ROC Curve Comparison - {' vs '.join(top_models)}')",
                            "plt.legend()", "plt.show()"]
            cells.append(_code("\n".join(plot_lines)))

        cells.append(_md(f"## {'Overall' if is_cls else 'Final'} Model Comparison Table\nSummarizing all key metrics side by side for the final comparison."))
        if is_cls:
            comp_lines = ["comparison = pd.DataFrame({", "    'Model': [" + ", ".join(f"'{n_}'" for n_ in top_models) + "],",
                           "    'Accuracy': [" + ", ".join(f"{abbr_map[n_]}_accuracy" for n_ in top_models) + "],",
                           "    'Precision': [" + ", ".join(f"{abbr_map[n_]}_precision" for n_ in top_models) + "],",
                           "    'Recall': [" + ", ".join(f"{abbr_map[n_]}_recall" for n_ in top_models) + "],",
                           "    'F1 Score': [" + ", ".join(f"{abbr_map[n_]}_f1" for n_ in top_models) + "],",
                           "    'ROC-AUC': [" + ", ".join(f"{abbr_map[n_]}_roc_auc" for n_ in top_models) + "],",
                           "    'PR-AUC': [" + ", ".join(f"{abbr_map[n_]}_pr_auc" for n_ in top_models) + "],",
                           "})", "",
                           "comparison = comparison.sort_values(by='ROC-AUC', ascending=False).reset_index(drop=True)",
                           "comparison"]
            cells.append(_code("\n".join(comp_lines)))
            cells.append(_md("Bar-chart comparison across all models:"))
            cells.append(_code("plt.figure(figsize=(6,4))\nsns.barplot(data=comparison, x='Model', y='ROC-AUC')\n"
                                "plt.title('ROC-AUC Comparison Across Models')\nplt.ylim(0,1)\nplt.xticks(rotation=30, ha='right')\nplt.show()\n"
                                "# A higher bar means the model is better at ranking by risk/probability."))
        else:
            comp_lines = ["comparison = pd.DataFrame({", "    'Model': [" + ", ".join(f"'{n_}'" for n_ in top_models) + "],",
                           "    'R2 Score': [" + ", ".join(f"{abbr_map[n_]}_r2" for n_ in top_models) + "],",
                           "    'MAE': [" + ", ".join(f"{abbr_map[n_]}_mae" for n_ in top_models) + "],",
                           "    'RMSE': [" + ", ".join(f"{abbr_map[n_]}_rmse" for n_ in top_models) + "],",
                           "})", "",
                           "comparison = comparison.sort_values(by='R2 Score', ascending=False).reset_index(drop=True)",
                           "comparison"]
            cells.append(_code("\n".join(comp_lines)))
            cells.append(_md("Bar-chart comparison across all models:"))
            cells.append(_code("plt.figure(figsize=(6,4))\nsns.barplot(data=comparison, x='Model', y='R2 Score')\n"
                                "plt.title('R2 Score Comparison Across Models')\nplt.xticks(rotation=30, ha='right')\nplt.show()"))

        cells.append(_md(
            "## Conclusion\n"
            f"- All {n} models were trained on the same preprocessed train/test split for a fair comparison.\n"
            "- The comparison table above identifies which model generalizes best on this dataset.\n"
            "- Ensemble/boosted-tree models usually outperform a single tree or a purely linear model on tabular data with "
            "non-linear feature interactions, but linear models remain valuable for interpretability and speed.\n"
            "- For real deployment, also weigh interpretability against raw score — a simpler model that's easier to explain "
            "to stakeholders is sometimes preferable even if it scores marginally lower."
        ))
    else:
        only_name = top_models[0]
        metric_line = (f"- **{only_name}** was evaluated on a held-out test split (test_size={test_size}) of the data, "
                        f"targeting **{target_col}**.\n")
        cells.append(_md(
            "## Conclusion\n"
            + metric_line +
            "- All metrics above (Accuracy/Precision/Recall/F1/ROC-AUC or R2/MAE/RMSE, as applicable) were computed on the "
            "unseen test split, so they reflect out-of-sample performance, not training performance.\n"
            "- Re-run this notebook after changing `test_size`, adding features, or swapping the model constructor above "
            "to see how the metrics move."
        ))

    notebook = {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    return _json.dumps(notebook, indent=1)


# ============================================================
# CORE HELPERS
# ============================================================
_TARGET_KEYWORDS = ["target", "label", "class", "attrition", "outcome", "churn",
                     "result", "diagnosis", "default", "fraud", "response", "purchased"]


def detect_task_type(series, max_class_ratio=0.05, max_classes=20):
    """Return ('classification' | 'regression' | 'reject', reason_or_None)."""
    s = series.dropna()
    n = len(s)
    if n == 0:
        return "reject", "Target column is empty."
    nunique = s.nunique()
    if nunique <= 1:
        return "reject", "Target column is constant (only one value) — nothing to predict."
    if not pd.api.types.is_numeric_dtype(s):
        if nunique > max_classes:
            return "reject", f"Target has {nunique} unique text categories — looks like an identifier, not a label."
        return "classification", None
    ratio = nunique / n
    if nunique <= max_classes and ratio <= max_class_ratio * 4:
        return "classification", None
    is_int_like = pd.api.types.is_integer_dtype(s) or np.all(np.mod(s.astype(float), 1) == 0)
    if is_int_like and ratio > 0.95:
        return "reject", "Target column looks like a unique identifier (almost every row is a distinct integer)."
    return "regression", None


def guess_target_column(df):
    """Best-effort guess of a supervised target column; None if the dataset looks unsupervised."""
    candidates = []
    for idx, c in enumerate(df.columns):
        task, _ = detect_task_type(df[c])
        if task == "reject":
            continue
        nunique = df[c].nunique(dropna=True)
        score = 0
        words = re.findall(r"[a-z]+", re.sub(r"(?<!^)(?=[A-Z])", "_", c).lower())
        if any(k in words for k in _TARGET_KEYWORDS):
            score += 5
        if task == "classification" and 2 <= nunique <= 6:
            score += 2
        if nunique == 2:
            score += 1
        candidates.append((score, -idx, c))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][2]


def prep_features(df, target_col):
    df = df.copy()
    n = len(df)
    drop_cols = []
    for c in df.columns:
        if c == target_col:
            continue
        nunique = df[c].nunique(dropna=False)
        if nunique <= 1:
            drop_cols.append(c)  # constant column
        elif nunique / max(n, 1) > 0.9:
            drop_cols.append(c)  # id-like column (e.g. Loan_ID, EmployeeNumber) — not a real predictive feature
    df = df.drop(columns=drop_cols)
    X = df.drop(columns=[target_col])
    cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    for c in cat_cols:
        X[c] = LabelEncoder().fit_transform(X[c].astype(str))
    if X.shape[1] > 0:
        X = X.fillna(X.median(numeric_only=True))
    return X


@st.cache_data(show_spinner=False)
def run_classification(df, target_col, test_size):
    df = df.copy()
    non_numeric = not pd.api.types.is_numeric_dtype(df[target_col])
    y_raw = df[target_col].astype(str) if non_numeric else df[target_col]
    le = LabelEncoder()
    y = pd.Series(le.fit_transform(y_raw.astype(str) if non_numeric else y_raw), index=df.index)
    class_names = [str(c) for c in le.classes_]
    is_binary = len(class_names) == 2

    X = prep_features(df, target_col)
    counts = y.value_counts()
    strat = y if counts.min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=strat
    )
    scaler = StandardScaler()
    X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns, index=X_train.index)
    X_test_s = pd.DataFrame(scaler.transform(X_test), columns=X.columns, index=X_test.index)

    avg = "binary" if is_binary else "weighted"
    min_fold = max(2, min(5, y_train.value_counts().min()))
    cv = StratifiedKFold(n_splits=min_fold, shuffle=True, random_state=RANDOM_STATE)

    results, roc_data, trained = {}, {}, {}
    for name, (model, needs_scale) in CLS_ZOO.items():
        xtr, xte = (X_train_s, X_test_s) if needs_scale else (X_train, X_test)
        try:
            model.fit(xtr, y_train)
            y_pred = model.predict(xte)
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, average=avg, zero_division=0)
            rec = recall_score(y_test, y_pred, average=avg, zero_division=0)
            f1 = f1_score(y_test, y_pred, average=avg, zero_division=0)
            auc, fpr, tpr = None, None, None
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(xte)
                try:
                    if is_binary:
                        auc = roc_auc_score(y_test, proba[:, 1]) * 100
                        fpr, tpr, _ = roc_curve(y_test, proba[:, 1])
                    else:
                        auc = roc_auc_score(y_test, proba, multi_class="ovr", average="weighted") * 100
                except Exception:
                    auc = None
            cv_scores = cross_val_score(model, xtr, y_train, cv=cv, scoring="accuracy")
            cm = confusion_matrix(y_test, y_pred)
            results[name] = dict(accuracy=acc * 100, precision=prec * 100, recall=rec * 100,
                                  f1_score=f1 * 100, roc_auc=auc,
                                  cv_mean=cv_scores.mean() * 100, cv_std=cv_scores.std() * 100,
                                  confusion_matrix=cm)
            if fpr is not None:
                roc_data[name] = (fpr, tpr)
            trained[name] = model
        except Exception as e:
            results[name] = dict(error=str(e))

    feat_imp = None
    if "Random Forest" in trained:
        imp = trained["Random Forest"].feature_importances_
        feat_imp = sorted(zip(X.columns, imp), key=lambda t: t[1], reverse=True)[:15]

    meta = dict(n_rows=len(df), n_features=X.shape[1], test_size=len(X_test), train_size=len(X_train),
                target=target_col, class_names=class_names, is_binary=is_binary,
                pos_rate=round(float((y == (1 if is_binary else y.mode()[0])).mean()) * 100, 2))
    return results, roc_data, feat_imp, meta


@st.cache_data(show_spinner=False)
def run_regression(df, target_col, test_size):
    df = df.copy()
    y = df[target_col].astype(float)
    X = prep_features(df, target_col)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE
    )
    scaler = StandardScaler()
    X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns, index=X_train.index)
    X_test_s = pd.DataFrame(scaler.transform(X_test), columns=X.columns, index=X_test.index)
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    results, trained, preds = {}, {}, {}
    for name, (model, needs_scale) in REG_ZOO.items():
        xtr, xte = (X_train_s, X_test_s) if needs_scale else (X_train, X_test)
        try:
            model.fit(xtr, y_train)
            y_pred = model.predict(xte)
            r2 = r2_score(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)
            rmse = mean_squared_error(y_test, y_pred) ** 0.5
            cv_scores = cross_val_score(model, xtr, y_train, cv=cv, scoring="r2")
            results[name] = dict(r2=r2 * 100, mae=mae, rmse=rmse,
                                  cv_mean=cv_scores.mean() * 100, cv_std=cv_scores.std() * 100)
            trained[name] = model
            preds[name] = (y_test.values.tolist(), y_pred.tolist())
        except Exception as e:
            results[name] = dict(error=str(e))

    feat_imp = None
    if "Random Forest" in trained:
        imp = trained["Random Forest"].feature_importances_
        feat_imp = sorted(zip(X.columns, imp), key=lambda t: t[1], reverse=True)[:15]

    meta = dict(n_rows=len(df), n_features=X.shape[1], test_size=len(X_test), train_size=len(X_train),
                target=target_col, y_min=float(y.min()), y_max=float(y.max()), y_mean=float(y.mean()))
    return results, preds, feat_imp, meta


@st.cache_data(show_spinner=False)
def run_clustering(df, k):
    X = df.copy()
    drop_cols = [c for c in X.columns if X[c].nunique(dropna=False) <= 1]
    X = X.drop(columns=drop_cols)
    cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    for c in cat_cols:
        X[c] = LabelEncoder().fit_transform(X[c].astype(str))
    X = X.fillna(X.median(numeric_only=True))
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    max_k = min(9, len(X) - 1) if len(X) > 3 else 2
    ks = list(range(2, max(3, max_k)))
    inertias, sils = [], []
    for kk in ks:
        km = KMeans(n_clusters=kk, random_state=RANDOM_STATE, n_init=10).fit(Xs)
        inertias.append(km.inertia_)
        sils.append(silhouette_score(Xs, km.labels_))

    km_final = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(Xs)
    labels = km_final.labels_
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(Xs)
    profile = X.copy()
    profile["Cluster"] = labels
    cluster_profile = profile.groupby("Cluster").mean(numeric_only=True)
    return ks, inertias, sils, labels, coords, cluster_profile


# ============================================================
# SIDEBAR — DATA UPLOAD & SETTINGS
# ============================================================
st.sidebar.markdown("## 🛫 Attrition Intelligence")
st.sidebar.caption("Upload any dataset. It auto-detects the right ML approach.")
st.sidebar.markdown("---")

uploaded = st.sidebar.file_uploader("Upload CSV or Excel dataset", type=["csv", "xlsx", "xls"])
use_sample = False
if uploaded is None:
    use_sample = st.sidebar.checkbox("Use sample dataset (IBM HR Attrition)", value=True)

if uploaded is not None:
    fname = uploaded.name.lower()
    try:
        if fname.endswith((".xlsx", ".xls")):
            xls = pd.ExcelFile(uploaded)
            sheet = xls.sheet_names[0]
            if len(xls.sheet_names) > 1:
                sheet = st.sidebar.selectbox("Sheet", xls.sheet_names, index=0)
            df_raw = xls.parse(sheet)
        else:
            df_raw = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Couldn't read this file: {e}")
        st.stop()
elif use_sample:
    df_raw = pd.read_csv("data/WA_Fn-UseC_-HR-Employee-Attrition.csv")
else:
    st.title("🛫 Attrition Intelligence")
    st.info("👈 Upload a CSV or Excel file from the sidebar, or tick **Use sample dataset** to get started.")
    st.stop()

st.sidebar.markdown("---")
all_cols = df_raw.columns.tolist()
guessed = guess_target_column(df_raw)
target_options = [NO_TARGET_OPTION] + all_cols
default_idx = target_options.index(guessed) if guessed in target_options else 0

target_col = st.sidebar.selectbox(
    "Target / label column",
    target_options, index=default_idx,
    help="Pick the column you want to predict. If your data has no label column, "
         "choose the unsupervised option at the top."
)

test_size = st.sidebar.slider("Test set size", 0.1, 0.4, 0.2, 0.05)
run_btn = st.sidebar.button("🚀 Analyze dataset", type="primary", use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.caption(
    "The app checks your target column: text/low-cardinality → **Classification**, "
    "continuous numeric → **Regression**, none selected or unusable → **Unsupervised**."
)

# ============================================================
# MAIN LOGIC
# ============================================================
if run_btn:
    st.session_state["go"] = True
    st.session_state["target_col"] = target_col
    st.session_state["test_size"] = test_size

if not st.session_state.get("go"):
    st.markdown("# 🛫 Attrition Intelligence")
    st.write(f"Loaded dataset preview ({df_raw.shape[0]} rows × {df_raw.shape[1]} columns):")
    st.dataframe(df_raw.head(20), use_container_width=True)
    if guessed:
        st.info(f"👈 Detected a likely target column: **{guessed}**. Adjust it if needed, then click **Analyze dataset**.")
    else:
        st.warning("👈 No obvious label column was detected — this dataset may be unsupervised. "
                    "Select a target column if you have one, or click **Analyze dataset** to confirm.")
    st.stop()

target_col = st.session_state["target_col"]
test_size = st.session_state["test_size"]

st.markdown("# 🛫 Attrition Intelligence")

# ---------------- Branch 1: no target selected -> unsupervised ----------------
if target_col == NO_TARGET_OPTION:
    task_type, reason = "unsupervised", None
else:
    task_type, reason = detect_task_type(df_raw[target_col])
    if task_type != "reject":
        _feat_check = prep_features(df_raw, target_col)
        if _feat_check.shape[1] == 0:
            task_type, reason = "reject", ("Every other column is either constant or looks like a unique identifier — "
                                            "there are no usable predictor columns left for this target.")

if task_type in ("unsupervised", "reject"):
    st.markdown(f"""
    <div class="warn-banner">
    <span style="font-family:'Courier New',monospace;font-size:11px;letter-spacing:2px;color:#e2637a;">⚠️ NO USABLE LABEL DETECTED</span>
    <h2 style="margin:8px 0 6px 0;">This dataset looks unsupervised</h2>
    <p style="margin:0;">{"You didn't select a target column." if task_type=="unsupervised" else f"The column <b>{target_col}</b> can't be used as a label: {reason}"}
    Supervised training (classification/regression) needs a labeled target column, so it can't run on this data as-is.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        "**What you can do:** pick a different target column in the sidebar if this dataset does have one, "
        "or explore the data below with unsupervised clustering instead."
    )

    with st.expander("🔍 Explore with unsupervised learning (KMeans clustering) — optional", expanded=True):
        numeric_ready_cols = [c for c in df_raw.columns if df_raw[c].nunique(dropna=False) > 1]
        if len(numeric_ready_cols) < 2:
            st.info("Not enough usable columns to cluster.")
        else:
            k = st.slider("Number of clusters (k)", 2, 8, 3)
            ks, inertias, sils, labels, coords, cluster_profile = run_clustering(df_raw[numeric_ready_cols], k)

            cc1, cc2 = st.columns(2)
            with cc1:
                fig_elbow = go.Figure()
                fig_elbow.add_trace(go.Scatter(x=ks, y=inertias, mode="lines+markers", line=dict(color="#e3a857")))
                fig_elbow.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                         title="Elbow method (inertia vs k)", xaxis_title="k", yaxis_title="Inertia", height=360)
                st.plotly_chart(fig_elbow, use_container_width=True)
            with cc2:
                fig_sil = go.Figure()
                fig_sil.add_trace(go.Scatter(x=ks, y=sils, mode="lines+markers", line=dict(color="#4fd1c5")))
                fig_sil.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                       title="Silhouette score vs k (higher is better)", xaxis_title="k", yaxis_title="Silhouette", height=360)
                st.plotly_chart(fig_sil, use_container_width=True)

            fig_scatter = px.scatter(
                x=coords[:, 0], y=coords[:, 1], color=labels.astype(str),
                color_discrete_sequence=PALETTE,
                labels={"x": "PCA-1", "y": "PCA-2", "color": "Cluster"},
                title=f"KMeans clusters (k={k}) projected to 2D via PCA"
            )
            fig_scatter.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=420)
            st.plotly_chart(fig_scatter, use_container_width=True)

            st.markdown("##### Cluster profile (average feature values per cluster)")
            st.dataframe(cluster_profile.style.background_gradient(cmap="YlOrBr", axis=0), use_container_width=True)
    st.stop()

# ---------------- Branch 2: classification ----------------
if task_type == "classification":
    with st.spinner("Training classification models..."):
        results, roc_data, feat_imp, meta = run_classification(df_raw, target_col, test_size)

    valid_results = {k: v for k, v in results.items() if "error" not in v}
    if not valid_results:
        st.error("All models failed to train on this target/feature combination. Try a different target column.")
        st.stop()

    sort_metric = st.sidebar.selectbox("Rank leaderboard by", ["Accuracy", "F1 Score", "ROC-AUC", "Precision", "Recall"], index=0)
    metric_key_map = {"Accuracy": "accuracy", "F1 Score": "f1_score", "ROC-AUC": "roc_auc", "Precision": "precision", "Recall": "recall"}
    key = metric_key_map[sort_metric]
    ranked = sorted(valid_results, key=lambda n: (valid_results[n][key] or 0), reverse=True)
    best_name = ranked[0]
    best = valid_results[best_name]

    st.markdown(f"""
    <div class="task-banner">
    <span style="font-family:'Courier New',monospace;font-size:11px;letter-spacing:2px;color:#4fd1c5;">✅ SUPERVISED DATASET DETECTED</span>
    <h3 style="margin:6px 0 0 0;">Task: Classification ({len(meta['class_names'])} classes{" — binary" if meta['is_binary'] else ""})</h3>
    </div>
    """, unsafe_allow_html=True)
    st.caption(f"Target: **{meta['target']}** · {meta['n_rows']} rows · {meta['n_features']} features · "
               f"{meta['train_size']} train / {meta['test_size']} test · classes: {', '.join(meta['class_names'])}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records", meta["n_rows"])
    c2.metric("Models trained", len(valid_results))
    c3.metric(f"Best {sort_metric}", f"{best[key]:.2f}%")
    c4.metric("Best model", best_name)

    st.markdown("---")
    st.markdown(f"""
    <div class="champion-banner">
    <span style="font-family:'Courier New',monospace;font-size:11px;letter-spacing:2px;color:#4fd1c5;">🏆 MOST SUITABLE ALGORITHM FOR THIS DATASET</span>
    <h2 style="margin:6px 0 6px 0;">{best_name}</h2>
    <p style="margin:0;">{MODEL_NOTES.get(best_name, "")} It achieved the highest {sort_metric} ({best[key]:.2f}%) on this dataset's held-out test split.</p>
    </div>
    """, unsafe_allow_html=True)

    bc1, bc2, bc3, bc4, bc5 = st.columns(5)
    bc1.metric("Accuracy", f"{best['accuracy']:.2f}%")
    bc2.metric("Precision", f"{best['precision']:.2f}%")
    bc3.metric("Recall", f"{best['recall']:.2f}%")
    bc4.metric("F1 Score", f"{best['f1_score']:.2f}%")
    bc5.metric("ROC-AUC", f"{best['roc_auc']:.2f}%" if best['roc_auc'] else "N/A")

    st.markdown("---")
    tab1, tab2, tab3 = st.tabs(["📋 Leaderboard", "🔍 Choose a model", "📊 Comparison charts"])

    with tab1:
        st.subheader(f"All models, ranked by {sort_metric} (highest first)")
        rows = []
        for i, name in enumerate(ranked, start=1):
            r = valid_results[name]
            rows.append({
                "Rank": i, "Model": name, "Accuracy %": round(r["accuracy"], 2),
                "Precision %": round(r["precision"], 2), "Recall %": round(r["recall"], 2),
                "F1 Score %": round(r["f1_score"], 2), "ROC-AUC %": round(r["roc_auc"], 2) if r["roc_auc"] else None,
                "CV Accuracy %": f"{r['cv_mean']:.2f} ± {r['cv_std']:.2f}",
            })
        lb_df = pd.DataFrame(rows)
        st.dataframe(
            lb_df.style.background_gradient(subset=["Accuracy %", "F1 Score %"], cmap="YlOrBr").format(precision=2),
            use_container_width=True, hide_index=True, height=(len(rows) + 1) * 36
        )
        st.success(f"✅ **{best_name}** gives the highest {sort_metric} ({best[key]:.2f}%) — recommended model for this dataset.")
        failed = {k: v for k, v in results.items() if "error" in v}
        if failed:
            with st.expander(f"{len(failed)} model(s) failed to train"):
                for n, v in failed.items():
                    st.caption(f"**{n}**: {v['error']}")

        st.markdown("#### 📥 Download the training notebook for a top-3 model")
        st.caption("Each button generates a self-contained .ipynb (same structure as a standard model-evaluation "
                    "notebook) using the exact model + hyperparameters that produced these results.")
        dl_cols = st.columns(3)
        for i, name in enumerate(ranked[:3]):
            nb_json = generate_executed_notebook(df_raw, name, "classification", target_col, test_size)
            safe_name = re.sub(r"[^A-Za-z0-9]+", "_", name)
            dl_cols[i].download_button(
                label=f"⬇️ Rank #{i+1}: {name}",
                data=nb_json,
                file_name=f"Rank{i+1}_{safe_name}_{re.sub(r'[^A-Za-z0-9]+','_', target_col)}.ipynb",
                mime="application/x-ipynb+json",
                use_container_width=True,
                key=f"dl_cls_top3_{i}",
            )

    with tab2:
        st.subheader("Pick a model to inspect its output")
        chosen = st.selectbox("Model", ranked, index=0, format_func=lambda n: f"{n}  (Rank #{ranked.index(n)+1})")
        r = valid_results[chosen]

        chosen_nb = generate_executed_notebook(df_raw, chosen, "classification", target_col, test_size)
        st.download_button(
            label=f"⬇️ Download full notebook for {chosen} (Rank #{ranked.index(chosen)+1})",
            data=chosen_nb,
            file_name=f"{re.sub(r'[^A-Za-z0-9]+','_', chosen)}_{re.sub(r'[^A-Za-z0-9]+','_', target_col)}.ipynb",
            mime="application/x-ipynb+json",
            key="dl_cls_chosen",
        )

        oc1, oc2, oc3, oc4, oc5 = st.columns(5)
        oc1.metric("Accuracy", f"{r['accuracy']:.2f}%")
        oc2.metric("Precision", f"{r['precision']:.2f}%")
        oc3.metric("Recall", f"{r['recall']:.2f}%")
        oc4.metric("F1 Score", f"{r['f1_score']:.2f}%")
        oc5.metric("ROC-AUC", f"{r['roc_auc']:.2f}%" if r['roc_auc'] else "N/A")
        st.caption(MODEL_NOTES.get(chosen, ""))

        cc1, cc2 = st.columns(2)
        with cc1:
            cm = r["confusion_matrix"]
            fig_cm = px.imshow(cm, text_auto=True, color_continuous_scale="Oranges",
                                labels=dict(x="Predicted", y="Actual", color="Count"),
                                x=meta["class_names"], y=meta["class_names"])
            fig_cm.update_layout(title=f"Confusion Matrix — {chosen}", template="plotly_dark",
                                  paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=380)
            st.plotly_chart(fig_cm, use_container_width=True)
        with cc2:
            if chosen in roc_data:
                fpr, tpr = roc_data[chosen]
                fig_roc = go.Figure()
                fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", line=dict(color="#e3a857", width=3), name=chosen))
                fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#5d7089", dash="dash"), name="Random"))
                fig_roc.update_layout(title=f"ROC Curve — {chosen} (AUC={r['roc_auc']:.2f}%)" if r['roc_auc'] else f"ROC Curve — {chosen}",
                                       template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                       xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", height=380)
                st.plotly_chart(fig_roc, use_container_width=True)
            else:
                st.info("ROC curve isn't available for this model (no probability output, or multi-class without OVR AUC).")

        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=[r["accuracy"], r["precision"], r["recall"], r["f1_score"], r["roc_auc"] or 0],
            theta=["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"], fill="toself",
            line=dict(color="#e3a857")
        ))
        fig_radar.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                                 polar=dict(radialaxis=dict(range=[0, 100])),
                                 title=f"Metric radar — {chosen}", height=420)
        st.plotly_chart(fig_radar, use_container_width=True)

    with tab3:
        st.subheader("All models compared side by side")
        names_sorted = ranked
        m1, m2 = st.columns(2)
        with m1:
            fig_bar = go.Figure()
            fig_bar.add_trace(go.Bar(x=names_sorted, y=[valid_results[n]["accuracy"] for n in names_sorted],
                                      name="Accuracy %", marker_color="#4fd1c5"))
            fig_bar.add_trace(go.Bar(x=names_sorted, y=[valid_results[n]["f1_score"] for n in names_sorted],
                                      name="F1 Score %", marker_color="#e3a857"))
            fig_bar.update_layout(barmode="group", template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                                   plot_bgcolor="rgba(0,0,0,0)", title="Accuracy vs F1 Score", height=420, xaxis_tickangle=-45)
            st.plotly_chart(fig_bar, use_container_width=True)
        with m2:
            fig_auc = go.Figure(go.Bar(
                x=[valid_results[n]["roc_auc"] or 0 for n in names_sorted], y=names_sorted, orientation="h",
                marker_color=["#e3a857" if n == best_name else "#8b9fd6" for n in names_sorted]
            ))
            fig_auc.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                   title="ROC-AUC leaderboard", height=420, xaxis_range=[0, 100])
            st.plotly_chart(fig_auc, use_container_width=True)

        m3, m4 = st.columns(2)
        with m3:
            fig_roc_all = go.Figure()
            for i, n in enumerate(names_sorted):
                if n in roc_data:
                    fpr, tpr = roc_data[n]
                    fig_roc_all.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=n,
                                                       line=dict(color="#e3a857" if n == best_name else PALETTE[i % len(PALETTE)],
                                                                 width=3 if n == best_name else 1)))
            fig_roc_all.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#5d7089", dash="dash"), name="Random"))
            fig_roc_all.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                       title="ROC curves — all models", height=440,
                                       xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
            st.plotly_chart(fig_roc_all, use_container_width=True)
        with m4:
            fig_scatter = go.Figure()
            for i, n in enumerate(names_sorted):
                r = valid_results[n]
                fig_scatter.add_trace(go.Scatter(x=[r["recall"]], y=[r["precision"]], mode="markers+text", text=[n],
                                                   textposition="top center",
                                                   marker=dict(size=16 if n == best_name else 10,
                                                               color="#e3a857" if n == best_name else PALETTE[i % len(PALETTE)]),
                                                   showlegend=False))
            fig_scatter.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                       title="Precision vs Recall", xaxis_title="Recall %", yaxis_title="Precision %", height=440)
            st.plotly_chart(fig_scatter, use_container_width=True)

        m5, m6 = st.columns(2)
        with m5:
            fig_cv = go.Figure(go.Bar(
                x=names_sorted, y=[valid_results[n]["cv_mean"] for n in names_sorted],
                error_y=dict(type="data", array=[valid_results[n]["cv_std"] for n in names_sorted]),
                marker_color=["#e3a857" if n == best_name else "#4fd1c5" for n in names_sorted]
            ))
            fig_cv.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                  title="Cross-validation accuracy stability", height=420, xaxis_tickangle=-45)
            st.plotly_chart(fig_cv, use_container_width=True)
        with m6:
            if feat_imp:
                fnames = [f[0] for f in feat_imp][::-1]
                fvals = [f[1] * 100 for f in feat_imp][::-1]
                fig_feat = go.Figure(go.Bar(x=fvals, y=fnames, orientation="h", marker_color="#e3a857"))
                fig_feat.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                        title="Top predictive features (Random Forest)", height=420)
                st.plotly_chart(fig_feat, use_container_width=True)
            else:
                st.info("Feature importance needs the Random Forest model to have trained successfully.")

        st.markdown("### Full metric table")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# ---------------- Branch 3: regression ----------------
elif task_type == "regression":
    with st.spinner("Training regression models..."):
        results, preds, feat_imp, meta = run_regression(df_raw, target_col, test_size)

    valid_results = {k: v for k, v in results.items() if "error" not in v}
    if not valid_results:
        st.error("All models failed to train on this target/feature combination. Try a different target column.")
        st.stop()

    sort_metric = st.sidebar.selectbox("Rank leaderboard by", ["R²", "RMSE (lower better)", "MAE (lower better)"], index=0)
    if sort_metric == "R²":
        ranked = sorted(valid_results, key=lambda n: valid_results[n]["r2"], reverse=True)
    elif sort_metric == "RMSE (lower better)":
        ranked = sorted(valid_results, key=lambda n: valid_results[n]["rmse"])
    else:
        ranked = sorted(valid_results, key=lambda n: valid_results[n]["mae"])
    best_name = ranked[0]
    best = valid_results[best_name]

    st.markdown(f"""
    <div class="task-banner">
    <span style="font-family:'Courier New',monospace;font-size:11px;letter-spacing:2px;color:#4fd1c5;">✅ SUPERVISED DATASET DETECTED</span>
    <h3 style="margin:6px 0 0 0;">Task: Regression (continuous numeric target)</h3>
    </div>
    """, unsafe_allow_html=True)
    st.caption(f"Target: **{meta['target']}** · {meta['n_rows']} rows · {meta['n_features']} features · "
               f"{meta['train_size']} train / {meta['test_size']} test · "
               f"range [{meta['y_min']:.2f}, {meta['y_max']:.2f}], mean {meta['y_mean']:.2f}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records", meta["n_rows"])
    c2.metric("Models trained", len(valid_results))
    c3.metric("Best R²", f"{best['r2']:.2f}%")
    c4.metric("Best model", best_name)

    st.markdown("---")
    st.markdown(f"""
    <div class="champion-banner">
    <span style="font-family:'Courier New',monospace;font-size:11px;letter-spacing:2px;color:#4fd1c5;">🏆 MOST SUITABLE ALGORITHM FOR THIS DATASET</span>
    <h2 style="margin:6px 0 6px 0;">{best_name}</h2>
    <p style="margin:0;">{MODEL_NOTES.get(best_name, "")} It ranked #1 by {sort_metric} on this dataset's held-out test split.</p>
    </div>
    """, unsafe_allow_html=True)

    bc1, bc2, bc3, bc4 = st.columns(4)
    bc1.metric("R²", f"{best['r2']:.2f}%")
    bc2.metric("MAE", f"{best['mae']:.3f}")
    bc3.metric("RMSE", f"{best['rmse']:.3f}")
    bc4.metric("CV R² (mean ± std)", f"{best['cv_mean']:.1f} ± {best['cv_std']:.1f}")

    st.markdown("---")
    tab1, tab2, tab3 = st.tabs(["📋 Leaderboard", "🔍 Choose a model", "📊 Comparison charts"])

    with tab1:
        st.subheader(f"All models, ranked by {sort_metric}")
        rows = []
        for i, name in enumerate(ranked, start=1):
            r = valid_results[name]
            rows.append({"Rank": i, "Model": name, "R² %": round(r["r2"], 2),
                          "MAE": round(r["mae"], 3), "RMSE": round(r["rmse"], 3),
                          "CV R² %": f"{r['cv_mean']:.2f} ± {r['cv_std']:.2f}"})
        lb_df = pd.DataFrame(rows)
        st.dataframe(lb_df.style.background_gradient(subset=["R² %"], cmap="YlOrBr").format(precision=2),
                     use_container_width=True, hide_index=True, height=(len(rows) + 1) * 36)
        st.success(f"✅ **{best_name}** is the most suitable algorithm for this dataset by {sort_metric}.")
        failed = {k: v for k, v in results.items() if "error" in v}
        if failed:
            with st.expander(f"{len(failed)} model(s) failed to train"):
                for n, v in failed.items():
                    st.caption(f"**{n}**: {v['error']}")

        st.markdown("#### 📥 Download the training notebook for a top-3 model")
        st.caption("Each button generates a self-contained .ipynb (same structure as a standard model-evaluation "
                    "notebook) using the exact model + hyperparameters that produced these results.")
        dl_cols = st.columns(3)
        for i, name in enumerate(ranked[:3]):
            nb_json = generate_executed_notebook(df_raw, name, "regression", target_col, test_size)
            safe_name = re.sub(r"[^A-Za-z0-9]+", "_", name)
            dl_cols[i].download_button(
                label=f"⬇️ Rank #{i+1}: {name}",
                data=nb_json,
                file_name=f"Rank{i+1}_{safe_name}_{re.sub(r'[^A-Za-z0-9]+','_', target_col)}.ipynb",
                mime="application/x-ipynb+json",
                use_container_width=True,
                key=f"dl_reg_top3_{i}",
            )

    with tab2:
        st.subheader("Pick a model to inspect its output")
        chosen = st.selectbox("Model", ranked, index=0, format_func=lambda n: f"{n}  (Rank #{ranked.index(n)+1})")
        r = valid_results[chosen]

        chosen_nb = generate_executed_notebook(df_raw, chosen, "regression", target_col, test_size)
        st.download_button(
            label=f"⬇️ Download full notebook for {chosen} (Rank #{ranked.index(chosen)+1})",
            data=chosen_nb,
            file_name=f"{re.sub(r'[^A-Za-z0-9]+','_', chosen)}_{re.sub(r'[^A-Za-z0-9]+','_', target_col)}.ipynb",
            mime="application/x-ipynb+json",
            key="dl_reg_chosen",
        )
        oc1, oc2, oc3, oc4 = st.columns(4)
        oc1.metric("R²", f"{r['r2']:.2f}%")
        oc2.metric("MAE", f"{r['mae']:.3f}")
        oc3.metric("RMSE", f"{r['rmse']:.3f}")
        oc4.metric("CV R²", f"{r['cv_mean']:.1f} ± {r['cv_std']:.1f}")
        st.caption(MODEL_NOTES.get(chosen, ""))

        y_true, y_pred = preds[chosen]
        cc1, cc2 = st.columns(2)
        with cc1:
            fig_pa = go.Figure()
            fig_pa.add_trace(go.Scatter(x=y_true, y=y_pred, mode="markers", marker=dict(color="#4fd1c5", size=6, opacity=0.6), name=chosen))
            lo, hi = min(y_true), max(y_true)
            fig_pa.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color="#e3a857", dash="dash"), name="Perfect prediction"))
            fig_pa.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                  title=f"Predicted vs Actual — {chosen}", xaxis_title="Actual", yaxis_title="Predicted", height=400)
            st.plotly_chart(fig_pa, use_container_width=True)
        with cc2:
            residuals = np.array(y_true) - np.array(y_pred)
            fig_res = px.histogram(residuals, nbins=30, color_discrete_sequence=["#e2637a"])
            fig_res.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                   title=f"Residual distribution — {chosen}", xaxis_title="Residual (actual - predicted)",
                                   showlegend=False, height=400)
            st.plotly_chart(fig_res, use_container_width=True)

    with tab3:
        st.subheader("All models compared side by side")
        names_sorted = ranked
        m1, m2 = st.columns(2)
        with m1:
            fig_r2 = go.Figure(go.Bar(x=names_sorted, y=[valid_results[n]["r2"] for n in names_sorted],
                                       marker_color=["#e3a857" if n == best_name else "#4fd1c5" for n in names_sorted]))
            fig_r2.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                  title="R² by model", height=420, xaxis_tickangle=-45)
            st.plotly_chart(fig_r2, use_container_width=True)
        with m2:
            fig_err = go.Figure()
            fig_err.add_trace(go.Bar(x=names_sorted, y=[valid_results[n]["mae"] for n in names_sorted], name="MAE", marker_color="#4fd1c5"))
            fig_err.add_trace(go.Bar(x=names_sorted, y=[valid_results[n]["rmse"] for n in names_sorted], name="RMSE", marker_color="#e3a857"))
            fig_err.update_layout(barmode="group", template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                   title="Error metrics by model (lower is better)", height=420, xaxis_tickangle=-45)
            st.plotly_chart(fig_err, use_container_width=True)

        m3, m4 = st.columns(2)
        with m3:
            fig_cv = go.Figure(go.Bar(
                x=names_sorted, y=[valid_results[n]["cv_mean"] for n in names_sorted],
                error_y=dict(type="data", array=[valid_results[n]["cv_std"] for n in names_sorted]),
                marker_color=["#e3a857" if n == best_name else "#4fd1c5" for n in names_sorted]
            ))
            fig_cv.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                  title="Cross-validation R² stability", height=420, xaxis_tickangle=-45)
            st.plotly_chart(fig_cv, use_container_width=True)
        with m4:
            if feat_imp:
                fnames = [f[0] for f in feat_imp][::-1]
                fvals = [f[1] * 100 for f in feat_imp][::-1]
                fig_feat = go.Figure(go.Bar(x=fvals, y=fnames, orientation="h", marker_color="#e3a857"))
                fig_feat.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                        title="Top predictive features (Random Forest)", height=420)
                st.plotly_chart(fig_feat, use_container_width=True)
            else:
                st.info("Feature importance needs the Random Forest model to have trained successfully.")

        st.markdown("### Full metric table")
        st.dataframe(pd.DataFrame(rows if "rows" in dir() else []), use_container_width=True, hide_index=True)
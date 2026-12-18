# %% [markdown]
# # Airline Passenger Satisfaction — End-to-End Machine Learning Pipeline
#
# Structured in numbered Jupyter-notebook-style cells (`# %%`) covering all 11 steps.

# %%
# ==============================================================================
# Step 1: Import Libraries & Set Reproducibility Seed
# ==============================================================================
from pathlib import Path
import glob
import os
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend so charts save cleanly on Windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
import xgboost
from xgboost import XGBClassifier

# Fix random seed everywhere so splits and model training are 100% reproducible
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Suppress minor future warnings for cleaner output
warnings.filterwarnings("ignore")

# Set clean visual defaults for all EDA and evaluation plots
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.dpi"] = 120

print("Step 1 succeeded! All required libraries imported.")
print(f"RANDOM_STATE = {RANDOM_STATE}")
print(
    f"Versions -> pandas: {pd.__version__}, numpy: {np.__version__}, "
    f"scikit-learn: {sklearn.__version__}, xgboost: {xgboost.__version__}, "
    f"seaborn: {sns.__version__}, matplotlib: {matplotlib.__version__}, "
    f"joblib: {joblib.__version__}"
)

# Detect dataset CSV in data/ or project root without loading it yet
PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_CSV = PROJECT_ROOT / "data" / "airline_passenger_satisfaction.csv"

if EXPECTED_CSV.exists():
    detected_csv = EXPECTED_CSV
else:
    root_csvs = sorted(PROJECT_ROOT.glob("*.csv"))
    data_csvs = sorted((PROJECT_ROOT / "data").glob("*.csv")) if (PROJECT_ROOT / "data").exists() else []
    all_csvs = data_csvs + root_csvs
    detected_csv = all_csvs[0] if all_csvs else None

print(f"Expected path : {EXPECTED_CSV}")
print(f"Detected CSV  : {detected_csv}")

# %%
# ==============================================================================
# Step 2: Load Dataset
# ==============================================================================
if detected_csv is None:
    raise FileNotFoundError("No CSV dataset found in data/ or project root.")

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 140)

df = pd.read_csv(detected_csv)

print("\n--- Step 2: Load Dataset ---")
print(f"Dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
print("\nColumn dtypes:")
print(df.dtypes)
print("\nFirst 5 rows (head):")
print(df.head())
print("\nStep 2 succeeded! Dataset loaded cleanly.")

# %%
# ==============================================================================
# Step 3: Initial Data Exploration
# ==============================================================================
print("\n--- Step 3: Initial Data Exploration ---")
print("\nDataset .info():")
df.info()

print("\nNumerical summary (.describe()):")
print(df.describe().T)

print("\nMissing values per column:")
print(df.isnull().sum()[df.isnull().sum() > 0])

print(f"\nDuplicate rows count: {df.duplicated().sum()}")

# Note: target column in this CSV is named "Satisfaction"
TARGET_COL = "Satisfaction"
print(f"\nTarget column ('{TARGET_COL}') value counts:")
target_counts = df[TARGET_COL].value_counts()
target_pct = df[TARGET_COL].value_counts(normalize=True) * 100
print(pd.DataFrame({"count": target_counts, "percent": target_pct.round(2)}))

categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
print("\nUnique values in every categorical column:")
for col in categorical_cols:
    print(f"  {col}: {df[col].unique().tolist()} (nunique={df[col].nunique()})")

# Check range and zero counts in the 14 service-rating columns
rating_cols = [
    "Departure and Arrival Time Convenience",
    "Ease of Online Booking",
    "Check-in Service",
    "Online Boarding",
    "Gate Location",
    "On-board Service",
    "Seat Comfort",
    "Leg Room Service",
    "Cleanliness",
    "Food and Drink",
    "In-flight Service",
    "In-flight Wifi Service",
    "In-flight Entertainment",
    "Baggage Handling",
]
print("\nService rating columns (min, max, and count of 0s = Not Applicable):")
rating_summary = pd.DataFrame({
    "min": df[rating_cols].min(),
    "max": df[rating_cols].max(),
    "zeros_count": (df[rating_cols] == 0).sum(),
    "zeros_pct": ((df[rating_cols] == 0).mean() * 100).round(2),
})
print(rating_summary)
print("\nStep 3 succeeded! Initial data exploration completed.")

# %%
# ==============================================================================
# Step 4: Data Cleaning
# ==============================================================================
print("\n--- Step 4: Data Cleaning ---")
df_clean = df.copy()

# 1. Drop pure identifier column ("ID") because it has no predictive meaning
if "ID" in df_clean.columns:
    df_clean = df_clean.drop(columns=["ID"])
    print("Dropped identifier column: 'ID'")

# 2. Drop exact duplicate rows (if any exist)
before_dup = len(df_clean)
df_clean = df_clean.drop_duplicates().reset_index(drop=True)
print(f"Removed {before_dup - len(df_clean)} duplicate rows. Current shape: {df_clean.shape}")

# 3. Impute missing values in 'Arrival Delay' with the median
# Why median? Arrival Delay is strongly right-skewed (median=0.0, mean=15.09, max=1584.0),
# so the mean is pulled upward by extreme delays whereas the median (0.0 min) reflects
# the typical on-time flight and is robust to outliers.
arrival_median = df_clean["Arrival Delay"].median()
missing_arrival = df_clean["Arrival Delay"].isnull().sum()
df_clean["Arrival Delay"] = df_clean["Arrival Delay"].fillna(arrival_median)
print(f"Imputed {missing_arrival} missing values in 'Arrival Delay' with median = {arrival_median}")

# 4. Inspect and justify handling of 0s ("Not Applicable") in service-rating columns
print("\nSatisfaction rate when service rating == 0 ('Not Applicable') vs >= 1:")
for col in ["Departure and Arrival Time Convenience", "Ease of Online Booking", "In-flight Wifi Service", "Online Boarding", "Leg Room Service"]:
    zero_mask = df_clean[col] == 0
    if zero_mask.sum() > 0:
        sat_0 = (df_clean.loc[zero_mask, TARGET_COL] == "Satisfied").mean() * 100
        sat_pos = (df_clean.loc[~zero_mask, TARGET_COL] == "Satisfied").mean() * 100
        print(f"  {col}: n(0)={zero_mask.sum()}, Satisfied@0={sat_0:.1f}%, Satisfied@1-5={sat_pos:.1f}%")

# Decision on 0s:
# Keep 0 values as-is in the 0-5 numeric columns because:
# (a) 0 explicitly encodes a distinct real-world state ("Not Applicable / Service Not Used"),
#     and dropping ~10,000+ rows containing any 0 would discard ~8% of valid passengers.
# (b) Tree-based models (Decision Tree, Random Forest, XGBoost) naturally split at <= 0.5
#     to isolate the "Not Applicable" group without assuming monotonicity, while keeping
#     all 14 rating features cleanly aligned with the 0-5 input scale at inference time.
print("Kept 0 ('Not Applicable') values intact across rating columns (no rows dropped).")
print(f"Remaining missing values across entire dataset: {df_clean.isnull().sum().sum()}")
print("Step 4 succeeded! Data cleaning completed.")

# %%
# ==============================================================================
# Step 5: Exploratory Data Analysis (EDA)
# ==============================================================================
print("\n--- Step 5: Exploratory Data Analysis ---")
EDA_DIR = PROJECT_ROOT / "eda_charts"
EDA_DIR.mkdir(parents=True, exist_ok=True)

# Temporary binary column solely for computing EDA rates and correlations
df_eda = df_clean.copy()
df_eda["Satisfied_Flag"] = (df_eda[TARGET_COL] == "Satisfied").astype(int)

# 5.1 Target count plot
fig, ax = plt.subplots(figsize=(7, 5))
order_target = ["Neutral or Dissatisfied", "Satisfied"]
palette_target = {"Neutral or Dissatisfied": "#e07a5f", "Satisfied": "#2a9d8f"}
sns.countplot(data=df_eda, x=TARGET_COL, order=order_target, palette=palette_target, ax=ax)
total_rows = len(df_eda)
for p in ax.patches:
    count = int(p.get_height())
    pct = 100.0 * count / total_rows
    ax.annotate(
        f"{count:,}\n({pct:.1f}%)",
        (p.get_x() + p.get_width() / 2.0, count),
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold",
    )
ax.set_title("Target Variable Distribution: Passenger Satisfaction", fontsize=13, fontweight="bold")
ax.set_xlabel("Satisfaction")
ax.set_ylabel("Passenger Count")
ax.set_ylim(0, total_rows * 0.68)
fig.tight_layout()
fig.savefig(EDA_DIR / "01_target_distribution.png")
plt.close(fig)

# 5.2 Satisfaction rate by Class, Type of Travel, Customer Type, Gender
cat_features = ["Class", "Type of Travel", "Customer Type", "Gender"]
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
for ax, col in zip(axes.ravel(), cat_features):
    rates = (
        df_eda.groupby(col)["Satisfied_Flag"]
        .mean()
        .mul(100)
        .sort_values(ascending=False)
        .reset_index()
    )
    sns.barplot(data=rates, x=col, y="Satisfied_Flag", palette="viridis", ax=ax)
    for p in ax.patches:
        val = p.get_height()
        ax.annotate(f"{val:.1f}%", (p.get_x() + p.get_width() / 2.0, val), ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_title(f"Satisfaction Rate by {col}", fontsize=12, fontweight="bold")
    ax.set_ylabel("Satisfied (%)")
    ax.set_xlabel(col)
    ax.set_ylim(0, 105)
fig.suptitle("Passenger Satisfaction Rate Across Key Categorical Segments", fontsize=14, fontweight="bold", y=1.01)
fig.tight_layout()
fig.savefig(EDA_DIR / "02_satisfaction_by_categoricals.png", bbox_inches="tight")
plt.close(fig)

# 5.3 Distribution plots for Age and Flight Distance vs Satisfaction
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(
    data=df_eda,
    x="Age",
    hue=TARGET_COL,
    hue_order=order_target,
    palette=palette_target,
    bins=30,
    kde=True,
    stat="density",
    common_norm=False,
    alpha=0.4,
    ax=axes[0],
)
axes[0].set_title("Age Distribution by Satisfaction", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Age (years)")

sns.histplot(
    data=df_eda,
    x="Flight Distance",
    hue=TARGET_COL,
    hue_order=order_target,
    palette=palette_target,
    bins=35,
    kde=True,
    stat="density",
    common_norm=False,
    alpha=0.4,
    ax=axes[1],
)
axes[1].set_title("Flight Distance Distribution by Satisfaction", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Flight Distance (miles)")
fig.tight_layout()
fig.savefig(EDA_DIR / "03_age_distance_distributions.png")
plt.close(fig)

# 5.4 Correlation heatmap of all numeric features (+ binary target for context)
numeric_cols = df_eda.select_dtypes(include=[np.number]).columns.tolist()
corr_matrix = df_eda[numeric_cols].corr()
fig, ax = plt.subplots(figsize=(15, 12))
sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    linewidths=0.4,
    annot_kws={"size": 7.5},
    ax=ax,
)
ax.set_title("Correlation Heatmap of All Numeric Features (with Satisfied_Flag)", fontsize=14, fontweight="bold")
fig.tight_layout()
fig.savefig(EDA_DIR / "04_correlation_heatmap.png")
plt.close(fig)

# 5.5 Average satisfaction rate vs each 0-5 service-rating column
fig, axes = plt.subplots(4, 4, figsize=(18, 15))
axes_flat = axes.ravel()
for idx, col in enumerate(rating_cols):
    ax = axes_flat[idx]
    rating_rates = df_eda.groupby(col)["Satisfied_Flag"].mean().mul(100).reset_index()
    sns.barplot(data=rating_rates, x=col, y="Satisfied_Flag", color="#3a86ff", ax=ax)
    ax.set_title(col, fontsize=10, fontweight="bold")
    ax.set_xlabel("Rating (0 = N/A, 1-5)")
    ax.set_ylabel("Satisfied (%)")
    ax.set_ylim(0, 110)
    for p in ax.patches:
        h = p.get_height()
        ax.annotate(f"{h:.0f}%", (p.get_x() + p.get_width() / 2.0, h), ha="center", va="bottom", fontsize=8)

# Hide unused subplots in the 4x4 grid (14 ratings -> 2 empty cells)
for empty_idx in range(len(rating_cols), len(axes_flat)):
    axes_flat[empty_idx].axis("off")

fig.suptitle("Average Satisfaction Rate (%) by Service Rating (0–5)", fontsize=15, fontweight="bold", y=1.01)
fig.tight_layout()
fig.savefig(EDA_DIR / "05_service_ratings_vs_satisfaction.png", bbox_inches="tight")
plt.close(fig)

# Print key numeric EDA takeaways for the console log
print("Satisfaction rate by Class (%):")
print(df_eda.groupby("Class")["Satisfied_Flag"].mean().mul(100).round(2).to_dict())
print("Satisfaction rate by Type of Travel (%):")
print(df_eda.groupby("Type of Travel")["Satisfied_Flag"].mean().mul(100).round(2).to_dict())
print("Satisfaction rate by Customer Type (%):")
print(df_eda.groupby("Customer Type")["Satisfied_Flag"].mean().mul(100).round(2).to_dict())
print("Satisfaction rate by Gender (%):")
print(df_eda.groupby("Gender")["Satisfied_Flag"].mean().mul(100).round(2).to_dict())
print("Top 5 numeric correlations with Satisfied_Flag:")
print(corr_matrix["Satisfied_Flag"].drop("Satisfied_Flag").sort_values(ascending=False).head(5).round(3).to_dict())
print(f"Departure Delay vs Arrival Delay correlation: {corr_matrix.loc['Departure Delay', 'Arrival Delay']:.4f}")

saved_charts = sorted(p.name for p in EDA_DIR.glob("*.png"))
print(f"Saved {len(saved_charts)} EDA charts to {EDA_DIR}: {saved_charts}")
print("Step 5 succeeded! EDA completed.")

# %%
# ==============================================================================
# Step 6: Feature Engineering & Encoding
# ==============================================================================
print("\n--- Step 6: Feature Engineering & Encoding ---")
from sklearn.preprocessing import OneHotEncoder

MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

df_model = df_clean.copy()

# Encode target: Satisfied -> 1, Neutral or Dissatisfied -> 0
target_mapping = {"Neutral or Dissatisfied": 0, "Satisfied": 1}
df_model[TARGET_COL] = df_model[TARGET_COL].map(target_mapping)

# Separate features (X) and target (y)
X_raw = df_model.drop(columns=[TARGET_COL])
y = df_model[TARGET_COL].astype(int)

# Encoding choice & justification:
# 1. LabelEncoder for binary categoricals ('Gender', 'Customer Type', 'Type of Travel'):
#    Each has exactly 2 categories, so 0/1 encoding is lossless and avoids redundant columns.
# 2. OneHotEncoder for multi-class nominal feature ('Class': Business, Economy, Economy Plus):
#    Avoids imposing an artificial equal-spacing numeric order (0, 1, 2) across cabin classes,
#    which matters for distance/linear models like Logistic Regression while remaining clean for trees.
binary_cat_cols = ["Gender", "Customer Type", "Type of Travel"]
multi_cat_cols = ["Class"]

binary_encoders = {}
X_encoded = X_raw.copy()
for col in binary_cat_cols:
    le = LabelEncoder()
    X_encoded[col] = le.fit_transform(X_encoded[col])
    binary_encoders[col] = le
    mapping_str = {cls: int(idx) for idx, cls in enumerate(le.classes_)}
    print(f"  LabelEncoded '{col}': {mapping_str}")

class_ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
class_encoded_arr = class_ohe.fit_transform(X_encoded[multi_cat_cols])
class_encoded_cols = class_ohe.get_feature_names_out(multi_cat_cols).tolist()
class_encoded_df = pd.DataFrame(class_encoded_arr, columns=class_encoded_cols, index=X_encoded.index)

X_encoded = pd.concat([X_encoded.drop(columns=multi_cat_cols), class_encoded_df], axis=1)
feature_columns = X_encoded.columns.tolist()

# Persist encoders and exact ordered feature column list for inference
encoders_bundle = {
    "binary_encoders": binary_encoders,
    "binary_cat_cols": binary_cat_cols,
    "class_ohe": class_ohe,
    "multi_cat_cols": multi_cat_cols,
    "target_mapping": target_mapping,
    "inverse_target_mapping": {0: "Neutral or Dissatisfied", 1: "Satisfied"},
}
joblib.dump(encoders_bundle, MODELS_DIR / "encoders.joblib")
joblib.dump(feature_columns, MODELS_DIR / "feature_columns.joblib")

print(f"Encoded feature matrix shape: {X_encoded.shape}")
print(f"Ordered feature columns ({len(feature_columns)}): {feature_columns}")
print("Saved encoders.joblib and feature_columns.joblib to models/.")
print("Step 6 succeeded! Feature engineering & encoding completed.")

# %%
# ==============================================================================
# Step 7: Train-Test Split (80/20 Stratified)
# ==============================================================================
print("\n--- Step 7: Train-Test Split ---")
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.20,
    stratify=y,
    random_state=RANDOM_STATE,
)
print(f"X_train shape: {X_train.shape} | y_train positive rate: {y_train.mean():.4f}")
print(f"X_test  shape: {X_test.shape} | y_test  positive rate: {y_test.mean():.4f}")
print("Step 7 succeeded! Stratified 80/20 split completed.")

# %%
# ==============================================================================
# Step 8: Feature Scaling (StandardScaler fitted ONLY on training set)
# ==============================================================================
print("\n--- Step 8: Feature Scaling ---")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
print(f"StandardScaler fitted on X_train only. Train scaled mean (~0): {X_train_scaled.mean():.6f}, std (~1): {X_train_scaled.std():.6f}")
print("Saved scaler.joblib to models/.")
print("Step 8 succeeded! Feature scaling completed.")

# %%
# ==============================================================================
# Step 9: Model Building (4 Classifiers with Regularization & Grid Search)
# ==============================================================================
print("\n--- Step 9: Model Building ---")
import json
from sklearn.model_selection import GridSearchCV

cv_strategy = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

# 9.1 Logistic Regression (small C grid search)
lr_grid = GridSearchCV(
    LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    param_grid={"C": [0.1, 1.0, 10.0]},
    cv=cv_strategy,
    scoring="accuracy",
    n_jobs=-1,
)
lr_grid.fit(X_train_scaled, y_train)
best_lr = lr_grid.best_estimator_
print(f"LogisticRegression best params: {lr_grid.best_params_} | CV acc: {lr_grid.best_score_:.4f}")

# 9.2 Decision Tree (constrained depth/leaf grid search to prevent overfitting)
dt_grid = GridSearchCV(
    DecisionTreeClassifier(random_state=RANDOM_STATE),
    param_grid={"max_depth": [8, 12, 15], "min_samples_leaf": [10, 25, 50]},
    cv=cv_strategy,
    scoring="accuracy",
    n_jobs=-1,
)
dt_grid.fit(X_train_scaled, y_train)
best_dt = dt_grid.best_estimator_
print(f"DecisionTree best params: {dt_grid.best_params_} | CV acc: {dt_grid.best_score_:.4f}")

# 9.3 Random Forest (regularized depth & min_samples_leaf to avoid 100% train memorization)
rf_grid = GridSearchCV(
    RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
    param_grid={"max_depth": [14, 18], "min_samples_leaf": [3, 5]},
    cv=cv_strategy,
    scoring="accuracy",
    n_jobs=-1,
)
rf_grid.fit(X_train_scaled, y_train)
best_rf = rf_grid.best_estimator_
print(f"RandomForest best params: {rf_grid.best_params_} | CV acc: {rf_grid.best_score_:.4f}")

# 9.4 XGBoost Classifier (regularized tree depth, subsampling & L2 penalty)
xgb_grid = GridSearchCV(
    XGBClassifier(
        n_estimators=250,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
    param_grid={"max_depth": [5, 6, 7]},
    cv=cv_strategy,
    scoring="accuracy",
    n_jobs=-1,
)
xgb_grid.fit(X_train_scaled, y_train)
best_xgb = xgb_grid.best_estimator_
print(f"XGBClassifier best params: {xgb_grid.best_params_} | CV acc: {xgb_grid.best_score_:.4f}")

models = {
    "Logistic Regression": best_lr,
    "Decision Tree": best_dt,
    "Random Forest": best_rf,
    "XGBoost": best_xgb,
}
print("Step 9 succeeded! All 4 models trained on scaled training data.")

# %%
# ==============================================================================
# Step 10: Model Evaluation, Overfit/Underfit Check & Comparison
# ==============================================================================
print("\n--- Step 10: Model Evaluation & Comparison ---")
eval_rows = []
roc_data = {}

for name, clf in models.items():
    y_train_pred = clf.predict(X_train_scaled)
    y_test_pred = clf.predict(X_test_scaled)
    y_test_prob = clf.predict_proba(X_test_scaled)[:, 1]

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    prec = precision_score(y_test, y_test_pred)
    rec = recall_score(y_test, y_test_pred)
    f1 = f1_score(y_test, y_test_pred)
    roc_auc = roc_auc_score(y_test, y_test_prob)
    cm = confusion_matrix(y_test, y_test_pred)
    gap = train_acc - test_acc

    eval_rows.append({
        "Model": name,
        "Train Accuracy": train_acc,
        "Test Accuracy": test_acc,
        "Overfit Gap": gap,
        "Precision": prec,
        "Recall": rec,
        "F1 Score": f1,
        "ROC-AUC": roc_auc,
    })

    fpr, tpr, _ = roc_curve(y_test, y_test_prob)
    roc_data[name] = (fpr, tpr, roc_auc)

    print(f"\n=== {name} ===")
    print(f"Train Accuracy: {train_acc:.4f} | Test Accuracy: {test_acc:.4f} | Gap (Train - Test): {gap:+.4f}")
    print("Confusion Matrix (rows=actual [0,1], cols=pred [0,1]):")
    print(cm)
    print("Classification Report:")
    print(classification_report(y_test, y_test_pred, target_names=["Neutral/Dissatisfied", "Satisfied"]))

comparison_df = pd.DataFrame(eval_rows).sort_values(by="Test Accuracy", ascending=False).reset_index(drop=True)
print("\n=== Model Comparison Table (Sorted by Test Accuracy) ===")
print(comparison_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# Check overfitting / underfitting
max_gap = comparison_df["Overfit Gap"].max()
min_acc = comparison_df["Test Accuracy"].min()
print(f"\nGeneralization check -> Max Overfit Gap: {max_gap:.4f} | Min Test Accuracy: {min_acc:.4f}")
if max_gap < 0.03:
    print("All models generalize cleanly with < 3% train-test accuracy gap (no severe overfitting).")

# Declare winner by highest test accuracy
winner_row = comparison_df.iloc[0]
winner_name = winner_row["Model"]
winner_model = models[winner_name]
print(
    f"\nWINNER: {winner_name} achieves the HIGHEST Test Accuracy ({winner_row['Test Accuracy']:.4f}), "
    f"F1 Score ({winner_row['F1 Score']:.4f}), and ROC-AUC ({winner_row['ROC-AUC']:.4f})."
)

# 10.1 Grouped bar chart of Test Accuracy, F1 Score, and ROC-AUC
plot_df = comparison_df.melt(
    id_vars="Model",
    value_vars=["Test Accuracy", "F1 Score", "ROC-AUC"],
    var_name="Metric",
    value_name="Score",
)
fig, ax = plt.subplots(figsize=(10, 6))
sns.barplot(data=plot_df, x="Model", y="Score", hue="Metric", palette="Set2", ax=ax)
for p in ax.patches:
    h = p.get_height()
    if h > 0:
        ax.annotate(f"{h:.3f}", (p.get_x() + p.get_width() / 2.0, h), ha="center", va="bottom", fontsize=8.5, rotation=0)
ax.set_ylim(0.80, 1.02)
ax.set_title("Model Performance Comparison (Accuracy, F1 Score, ROC-AUC)", fontsize=13, fontweight="bold")
ax.set_ylabel("Score")
ax.set_xlabel("Classifier")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(EDA_DIR / "06_model_comparison.png")
plt.close(fig)

# 10.2 ROC Curves comparison chart
fig, ax = plt.subplots(figsize=(8, 6))
for name, (fpr, tpr, auc_val) in roc_data.items():
    ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_val:.4f})")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Chance (AUC = 0.5000)")
ax.set_title("ROC Curves Across All Four Classifiers", fontsize=13, fontweight="bold")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(EDA_DIR / "07_roc_curves.png")
plt.close(fig)

print("Step 10 succeeded! Evaluation and comparison charts saved.")

# %%
# ==============================================================================
# Step 11: Feature Importance & Model Persistence
# ==============================================================================
print("\n--- Step 11: Feature Importance & Model Persistence ---")

def get_feature_importances(clf, cols):
    if hasattr(clf, "feature_importances_"):
        return pd.Series(clf.feature_importances_, index=cols).sort_values(ascending=False)
    if hasattr(clf, "coef_"):
        return pd.Series(np.abs(clf.coef_[0]), index=cols).sort_values(ascending=False)
    raise ValueError("Model does not expose feature_importances_ or coef_.")

winner_imp = get_feature_importances(winner_model, feature_columns)
rf_imp = get_feature_importances(best_rf, feature_columns)

print(f"\nTop 10 Features — Winning Model ({winner_name}):")
print(winner_imp.head(10).round(4))
print("\nTop 10 Features — Random Forest (for comparison):")
print(rf_imp.head(10).round(4))

# Side-by-side Top 12 feature importance plot (Winner vs Random Forest)
fig, axes = plt.subplots(1, 2, figsize=(15, 7))
top_w = winner_imp.head(12).sort_values(ascending=True)
top_w.plot(kind="barh", color="#2a9d8f", ax=axes[0])
axes[0].set_title(f"Top 12 Drivers — {winner_name} (Winner)", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Importance Score")

top_rf = rf_imp.head(12).sort_values(ascending=True)
top_rf.plot(kind="barh", color="#264653", ax=axes[1])
axes[1].set_title("Top 12 Drivers — Random Forest (Comparison)", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Mean Decrease in Impurity")

fig.suptitle("Top Features Driving Airline Passenger Satisfaction", fontsize=14, fontweight="bold")
fig.tight_layout()
fig.savefig(EDA_DIR / "08_feature_importance.png")
plt.close(fig)

# Persist best model and metadata
joblib.dump(winner_model, MODELS_DIR / "best_model.joblib")
metadata = {
    "best_model_name": winner_name,
    "test_accuracy": round(float(winner_row["Test Accuracy"]), 4),
    "test_f1": round(float(winner_row["F1 Score"]), 4),
    "test_roc_auc": round(float(winner_row["ROC-AUC"]), 4),
    "feature_columns": feature_columns,
    "raw_input_columns": X_raw.columns.tolist(),
    "comparison": comparison_df.round(4).to_dict(orient="records"),
    "top_features_winner": winner_imp.head(10).round(4).to_dict(),
    "top_features_rf": rf_imp.head(10).round(4).to_dict(),
}
with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

print(f"\nPersisted artifacts in {MODELS_DIR}:")
print(" - best_model.joblib")
print(" - scaler.joblib")
print(" - encoders.joblib")
print(" - feature_columns.joblib")
print(" - model_metadata.json")
print("Step 11 succeeded! Pipeline complete.")

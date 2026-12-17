import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn import linear_model
import statsmodels.api as sm

from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import classification_report, confusion_matrix, recall_score, make_scorer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from sklearn.feature_selection import SelectFromModel
from sklearn.inspection import permutation_importance


# * ----- Load Data ---------------------------------------------------------------
from ucimlrepo import fetch_ucirepo 

# fetch dataset 
cardiotocography = fetch_ucirepo(id=193) 
  
# data (as pandas dataframes) 
X = cardiotocography.data.features
y = (cardiotocography.data.targets["NSP"] - 1).astype(int)
  
# metadata 
print(cardiotocography.metadata) 
  
# variable information 
print(cardiotocography.variables) 

# -------------------------------------------------------------------------------

# * ----- Define Train and Test Split for all models ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
  X, y, 
  test_size = 0.2, # 80-20 train/test split
  stratify = y, 
  random_state = 1)

cv = StratifiedKFold(
  n_splits = 5,
  shuffle = True,
  random_state = 42
)

scoring = {
  "f1_macro": "f1_macro",
  "balanced_acc": "balanced_accuracy",
  "recall_patho": make_scorer(
    recall_score,
    labels = [2.0],
    average = "macro"
  )
}

y_names = ["Normal", "Suspect", "Pathalogic"]
feature_names = X.columns.to_list()

# * ----- Multinomial Logistic Regression ------------------------------------------
X_train_scaled = StandardScaler().fit_transform(X_train)

model_lr = make_pipeline(
  StandardScaler(),
  linear_model.LogisticRegression(max_iter=10000, class_weight="balanced", random_state=0)
)
model_lr.fit(X_train, y_train)

y_pred_lr = model_lr.predict(X_test)

# Stratified K-Fold Cross-Validation
res = cross_validate(
  model_lr,
  X_train,
  y_train,
  cv = cv,
  scoring = scoring,
  n_jobs = -1
)

for k in scoring:
  s = res[f"test_{k}"]
  print(f"{k:13s} {s.mean():.3f} ± {s.std():.3f}")

# Multi LR Confusion Matrix
conf_matrix_lr = confusion_matrix(y_test, y_pred_lr)
print("Confusion Matrix: ")
print(conf_matrix_lr)

# Plot Confusion Matrix Heatmap
fig, ax = plt.subplots(figsize=(8, 6))

sns.heatmap(
    conf_matrix_lr,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=model_lr.classes_,
    yticklabels=model_lr.classes_,
    ax=ax
)
ax.set_xlabel("Predicted Class")
ax.set_ylabel("Actual Class")
ax.set_title("Confusion Matrix - Multinomial Logistic Regression")
fig.tight_layout()

# Classification Report
class_report_lr = classification_report(y_test, y_pred_lr, target_names=y_names)
print("Classification Report: ")
print(class_report_lr)

# * ----- Decision Tree ----------------------------------------------------------------
model_dt = make_pipeline(
  StandardScaler(),
  DecisionTreeClassifier(max_depth = 16, class_weight = "balanced", random_state = 0)
)
model_dt.fit(X_train, y_train)

y_pred_dt = model_dt.predict(X_test)

# Stratified K-Fold Cross-Validation
res_dt = cross_validate(
  model_dt,
  X_train,
  y_train,
  cv = cv,
  scoring = scoring,
  n_jobs = -1
)

for k in scoring:
  s = res_dt[f"test_{k}"]
  print(f"{k:13s} {s.mean():.3f} ± {s.std():.3f}")

# Feature Importance
importances_dt = model_dt.named_steps["decisiontreeclassifier"].feature_importances_

threshold = 0.05
selected_features_dt = X.columns[importances_dt > threshold]

X_train_dt_select = X_train[selected_features_dt]
X_test_dt_select = X_test[selected_features_dt]

# Train model using selected features only
dt_selected = DecisionTreeClassifier(max_depth = 16, class_weight = "balanced", random_state=8)
dt_selected.fit(X_train_dt_select, y_train)

res_dt_select = cross_validate(
  dt_selected,
  X_train_dt_select,
  y_train,
  cv = cv,
  scoring = scoring,
  n_jobs = -1
)

for k in scoring:
  s = res_dt_select[f"test_{k}"]
  print(f"{k:13s} {s.mean():.3f} ± {s.std():.3f}")

# Full DT model higher metrics

# * ----- Random Forest Classifier -----------------------------------------------------

model_rf = RandomForestClassifier(class_weight="balanced", random_state=0)
model_rf.fit(X_train, y_train)

y_pred_rf = model_rf.predict(X_test)

res_rf = cross_validate(
  model_rf,
  X_train,
  y_train,
  cv = cv,
  scoring = scoring,
  n_jobs = -1
)

for k in scoring:
  s = res_rf[f"test_{k}"]
  print(f"{k:13s} {s.mean():.3f} ± {s.std():.3f}")

# Random Forest Confusion Matrix
conf_matrix_rf = confusion_matrix(y_test, y_pred_rf)
print("Confusion Matrix: \n", conf_matrix_rf)

# Random Forest Classification Report
class_report_rf = classification_report(y_test, y_pred_rf, target_names=y_names)
print("Classification Report: \n", class_report_rf)


# Permutation Feature Importance
result_rf = permutation_importance(
  model_rf, X_test, y_test, n_repeats=10, random_state=0, n_jobs=-1,
  scoring="f1_macro"
)

perm_imp_df_rf = pd.DataFrame(
  {
    "Feature": feature_names,
    "Permutation Importance": result_rf.importances_mean
  }
).sort_values("Permutation Importance", ascending=False)

print(perm_imp_df_rf)

# * ----- XGBoost -------------------------------------------------------------
params = {
  "max_depth": 4,
  "learning_rate": 0.1,
  "n_estimators": 100,
  "alpha": 10
}

sw = compute_sample_weight("balanced", y_train)

model_xg = XGBClassifier(**params)
model_xg.fit(X_train, y_train, sample_weight=sw)
y_pred_xg = model_xg.predict(X_test)

# XGBoost Confusion Matrix
conf_matrix_xg = confusion_matrix(y_test, y_pred_xg)
print("Confusion Matrix: \n", conf_matrix_xg)

# XGBoost Classification Report
class_report_xg = classification_report(y_test, y_pred_xg, target_names=y_names)
print("Classification Report: \n", class_report_xg)


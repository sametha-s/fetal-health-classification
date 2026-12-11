import pandas as pd
import matplotlib.pyplot as plt

from sklearn import linear_model
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from sklearn.inspection import permutation_importance

# ! ----- Load Data ---------------------------------------------------------------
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

# ! ----- Define Train and Test Split for all models ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
  X, y, 
  test_size = 0.2, # 80-20 train/test split
  stratify = y, 
  random_state = 1)

y_names = ["Normal", "Suspect", "Pathalogic"]
feature_names = X.columns.to_list()

# ! ----- Multinomial Logistic Regression ------------------------------------------
model_lr = make_pipeline(
  StandardScaler(),
  linear_model.LogisticRegression(max_iter=10000, class_weight="balanced", random_state=0)
)
model_lr.fit(X_train, y_train)

y_pred_lr = model_lr.predict(X_test)

# Multi LR Confusion Matrix
conf_matrix_lr = confusion_matrix(y_test, y_pred_lr)
print("Confusion Matrix: ")
print(conf_matrix_lr)

# Classification Report
class_report_lr = classification_report(y_test, y_pred_lr, target_names=y_names)
print("Classification Report: ")
print(class_report_lr)

# ! ----- Random Forest Classifier -----------------------------------------------------

model_rf = RandomForestClassifier(class_weight="balanced", random_state=0)
model_rf.fit(X_train, y_train)

y_pred_rf = model_rf.predict(X_test)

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

# ! ----- XGBoost -------------------------------------------------------------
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


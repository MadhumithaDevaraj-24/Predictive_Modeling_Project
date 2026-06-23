# =====================================================
# PREDICTIVE MODELING USING MACHINE LEARNING
# =====================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
    classification_report
)

# =====================================================
# LOAD DATASET
# =====================================================

data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

print("Dataset Shape:", X.shape)
print("\nFirst 5 Records:")
print(X.head())

# =====================================================
# TRAIN TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =====================================================
# FEATURE SCALING
# =====================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =====================================================
# LOGISTIC REGRESSION MODEL
# =====================================================

lr_model = LogisticRegression(max_iter=10000)

lr_model.fit(X_train_scaled, y_train)

lr_pred = lr_model.predict(X_test_scaled)

lr_accuracy = accuracy_score(y_test, lr_pred)

print("\n==============================")
print("LOGISTIC REGRESSION")
print("==============================")
print("Accuracy:", lr_accuracy)

print("\nClassification Report:")
print(classification_report(y_test, lr_pred))

# =====================================================
# DECISION TREE MODEL
# =====================================================

dt_model = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)

dt_model.fit(X_train, y_train)

dt_pred = dt_model.predict(X_test)

dt_accuracy = accuracy_score(y_test, dt_pred)

print("\n==============================")
print("DECISION TREE")
print("==============================")
print("Accuracy:", dt_accuracy)

print("\nClassification Report:")
print(classification_report(y_test, dt_pred))

# =====================================================
# RANDOM FOREST MODEL
# =====================================================

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_pred)

print("\n==============================")
print("RANDOM FOREST")
print("==============================")
print("Accuracy:", rf_accuracy)

print("\nClassification Report:")
print(classification_report(y_test, rf_pred))

# =====================================================
# ACCURACY COMPARISON
# =====================================================

accuracies = {
    "Logistic Regression": lr_accuracy,
    "Decision Tree": dt_accuracy,
    "Random Forest": rf_accuracy
}

print("\n==============================")
print("MODEL COMPARISON")
print("==============================")

for model, acc in accuracies.items():
    print(f"{model}: {acc:.4f}")

best_model = max(accuracies, key=accuracies.get)

print("\nBest Model:", best_model)

# =====================================================
# BAR CHART OF ACCURACY
# =====================================================

plt.figure(figsize=(8,5))

plt.bar(
    accuracies.keys(),
    accuracies.values()
)

plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")

plt.show()

# =====================================================
# CONFUSION MATRIX
# =====================================================

cm = confusion_matrix(y_test, rf_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=data.target_names
)

disp.plot()

plt.title("Random Forest Confusion Matrix")
plt.show()

# =====================================================
# ROC CURVE
# =====================================================

rf_prob = rf_model.predict_proba(X_test)[:, 1]

fpr, tpr, thresholds = roc_curve(y_test, rf_prob)

roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8,6))

plt.plot(
    fpr,
    tpr,
    label=f"AUC = {roc_auc:.3f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")

plt.legend()

plt.show()

# =====================================================
# SAMPLE PREDICTION
# =====================================================

sample = X.iloc[[0]]

prediction = rf_model.predict(sample)

if prediction[0] == 1:
    print("\nPrediction: Benign")
else:
    print("\nPrediction: Malignant")

# =====================================================
# END OF PROJECT
# =====================================================
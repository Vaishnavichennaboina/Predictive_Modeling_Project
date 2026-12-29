
# =====================================================
# PROJECT: PREDICTIVE MODELING USING MACHINE LEARNING
# ALGORITHM: RANDOM FOREST CLASSIFIER
# =====================================================

# STEP 1: IMPORT LIBRARIES

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score
)

# STEP 2: CREATE RESULTS FOLDER

os.makedirs("results", exist_ok=True)

# STEP 3: LOAD DATASET

df = pd.read_csv("dataset/student_data.csv")

print("\n========== ORIGINAL DATASET ==========")
print(df.head())

print("\nDataset Shape:", df.shape)

# STEP 4: DATA INFORMATION

print("\n========== DATA INFORMATION ==========")
print(df.info())

# STEP 5: CHECK MISSING VALUES

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# STEP 6: REMOVE DUPLICATES

df.drop_duplicates(inplace=True)

# STEP 7: HANDLE MISSING VALUES

df.dropna(subset=["result"], inplace=True)

for column in ["study_hours", "attendance", "previous_marks"]:
    df[column] = df[column].fillna(df[column].median())

# STEP 8: SEPARATE INPUT AND OUTPUT

X = df[[
    "study_hours",
    "attendance",
    "previous_marks"
]]

y = df["result"].map({
    "Fail": 0,
    "Pass": 1
})

# Remove invalid target labels if any
valid_rows = y.notna()
X = X.loc[valid_rows]
y = y.loc[valid_rows].astype(int)

# STEP 9: SPLIT DATASET

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n========== DATA SPLITTING ==========")
print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# STEP 10: CREATE RANDOM FOREST MODEL

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# STEP 11: TRAIN MODEL

model.fit(X_train, y_train)

print("\nModel trained successfully!")

# STEP 12: MAKE PREDICTIONS

y_pred = model.predict(X_test)

y_probability = model.predict_proba(X_test)[:, 1]

# STEP 13: MODEL EVALUATION

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print("\n========== MODEL PERFORMANCE ==========")

print("Accuracy:", round(accuracy * 100, 2), "%")
print("Precision:", round(precision, 2))
print("Recall:", round(recall, 2))
print("F1 Score:", round(f1, 2))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Fail", "Pass"],
    zero_division=0
))

# STEP 14: CONFUSION MATRIX

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Fail", "Pass"],
    yticklabels=["Fail", "Pass"]
)

plt.title("Student Performance - Confusion Matrix")
plt.xlabel("Predicted Result")
plt.ylabel("Actual Result")

plt.tight_layout()
plt.savefig("results/confusion_matrix.png")
plt.show()

# STEP 15: ROC CURVE

if len(np.unique(y_test)) == 2:

    fpr, tpr, thresholds = roc_curve(
        y_test,
        y_probability
    )

    auc_score = roc_auc_score(
        y_test,
        y_probability
    )

    plt.figure(figsize=(7, 5))

    plt.plot(
        fpr,
        tpr,
        label=f"Random Forest (AUC = {auc_score:.2f})"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--"
    )

    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()

    plt.tight_layout()
    plt.savefig("results/roc_curve.png")
    plt.show()

    print("ROC AUC Score:", round(auc_score, 2))

# STEP 16: FEATURE IMPORTANCE

importance = model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

feature_importance.sort_values(
    by="Importance",
    ascending=False,
    inplace=True
)

print("\n========== FEATURE IMPORTANCE ==========")
print(feature_importance)

plt.figure(figsize=(7, 5))

sns.barplot(
    data=feature_importance,
    x="Importance",
    y="Feature"
)

plt.title("Feature Importance")
plt.tight_layout()
plt.savefig("results/feature_importance.png")
plt.show()

# STEP 17: PREDICT NEW STUDENT RESULT

new_student = pd.DataFrame({
    "study_hours": [6],
    "attendance": [75],
    "previous_marks": [65]
})

prediction = model.predict(new_student)

probability = model.predict_proba(new_student)[0][1]

print("\n========== NEW STUDENT PREDICTION ==========")

print("Study Hours:", new_student.iloc[0]["study_hours"])
print("Attendance:", new_student.iloc[0]["attendance"])
print("Previous Marks:", new_student.iloc[0]["previous_marks"])

if prediction[0] == 1:
    print("Predicted Result: PASS")
else:
    print("Predicted Result: FAIL")

print("Estimated Pass Probability:", round(probability * 100, 2), "%")

# STEP 18: SAVE PREDICTION RESULTS

prediction_result = pd.DataFrame({
    "Study Hours": new_student["study_hours"],
    "Attendance": new_student["attendance"],
    "Previous Marks": new_student["previous_marks"],
    "Predicted Result": ["Pass" if prediction[0] == 1 else "Fail"],
    "Pass Probability": [round(probability * 100, 2)]
})

prediction_result.to_csv(
    "results/prediction_result.csv",
    index=False
)

print("\nPrediction saved successfully!")

# STEP 19: SAVE MODEL

import joblib

joblib.dump(model, "results/student_model.pkl")

print("Model saved successfully!")

# STEP 20: FINAL MESSAGE

print("\n========================================")
print("PREDICTIVE MODELING PROJECT COMPLETED!")
print("========================================")
print("Check the results folder for output files.")

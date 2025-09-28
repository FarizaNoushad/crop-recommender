# train_model.py
"""
Train a Crop Recommendation model and save the trained model and encoders.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# ---------- Config ----------
DATA_PATH = "Crop_recommendation.csv"  # put your downloaded CSV here
MODEL_PATH = "crop_model.joblib"
ENCODER_PATH = "label_encoder.joblib"
TEST_SIZE = 0.2
RANDOM_STATE = 42

# ---------- Load dataset ----------
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset file not found: {DATA_PATH}. Put your CSV in the project folder.")

df = pd.read_csv(DATA_PATH)
print("Dataset loaded. Shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.head())

# ---------- Quick data check ----------
print("\nMissing values per column:")
print(df.isnull().sum())

# If target label column name is unknown, try common names:
possible_targets = ["label", "crop", "target", "class"]
target_col = None
for t in possible_targets:
    if t in df.columns:
        target_col = t
        break
# if not found, assume last column is target
if target_col is None:
    target_col = df.columns[-1]
print(f"\nUsing target column: {target_col}")

# ---------- Features and target ----------
X = df.drop(columns=[target_col])
y = df[target_col]

print("\nFeature columns:", X.columns.tolist())
print("Number of classes (crops):", y.nunique())
print("Classes:", y.unique())

# ---------- Encode target labels ----------
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
print("\nLabel encoding mapping (class -> number):")
for cls, code in zip(label_encoder.classes_, range(len(label_encoder.classes_))):
    print(f"{code} -> {cls}")

# ---------- Train/test split ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_encoded
)
print(f"\nTrain size: {X_train.shape}, Test size: {X_test.shape}")

# ---------- Model training ----------
# Random Forest is robust and works well for this problem.
model = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
print("\nTraining RandomForestClassifier...")
model.fit(X_train, y_train)

# ---------- Evaluation ----------
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {acc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

# Confusion matrix (visual)
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
print("Saved confusion matrix plot to confusion_matrix.png")

# Optional: cross-validation score
cv_scores = cross_val_score(model, X, y_encoded, cv=5)
print(f"\n5-fold CV accuracy: mean={cv_scores.mean():.4f}, std={cv_scores.std():.4f}")

# ---------- Save model and encoder ----------
joblib.dump(model, MODEL_PATH)
joblib.dump(label_encoder, ENCODER_PATH)
print(f"\nSaved model to {MODEL_PATH}")
print(f"Saved label encoder to {ENCODER_PATH}")

# ---------- Example prediction using the trained model ----------
# Example: replace values with realistic test numbers or take from X_test
sample = X_test.iloc[0:1]
pred_code = model.predict(sample)[0]
pred_label = label_encoder.inverse_transform([pred_code])[0]
print("\nExample input (first test row):")
print(sample.to_dict(orient="records")[0])
print("Predicted crop:", pred_label)

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pickle

# ---------------- Load Dataset ----------------
# CSV must have columns: age, avg_congruent_rt, avg_incongruent_rt, correct, wrong, interference, zone
df = pd.read_csv("stroopdataset.csv")

# Features and target
X = df[["age", "avg_congruent_rt", "avg_incongruent_rt", "correct", "wrong", "interference"]]
y = df["zone"]  # Example: 0=low,1=medium,2=high

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# Evaluate
y_pred = model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
print(f" Test Accuracy: {acc:.2f}")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("Classification Report:")
print(classification_report(y_test, y_pred))

# Save model and scaler
pickle.dump(model, open("stroop_model.pkl", "wb"))
pickle.dump(scaler, open("stroop_scaler.pkl", "wb"))

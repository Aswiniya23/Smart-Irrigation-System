import os
import json
import numpy as np
import pandas as pd

from tensorflow.keras.models import load_model
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# 1. Load existing training data

data = np.load("lstm_train_test.npz")

X_train = data["X_train"]
y_train = data["y_train"]

# 2. Create validation data

X_fit, X_val, y_fit, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

print("Validation samples:", len(X_val))

# 3. Load existing trained model

model = load_model(
    "models/lstm_rainfall_model.keras"
)

# 4. Generate prediction probabilities

probabilities = model.predict(
    X_val,
    verbose=1
).ravel()

# 5. Test different thresholds

thresholds = [
    0.30, 0.35, 0.40, 0.45, 0.50,
    0.55, 0.60, 0.65, 0.70
]

results = []

for threshold in thresholds:

    predictions = (
        probabilities >= threshold
    ).astype(int)

    results.append({
        "Threshold": threshold,
        "Accuracy": accuracy_score(
            y_val, predictions
        ),
        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_val, predictions, zero_division=0
        ),
        "ROC AUC": roc_auc_score(
            y_val, probabilities
        )
    })

# 6. Display comparison

df = pd.DataFrame(results)

print("\nTHRESHOLD COMPARISON")
print(df.to_string(index=False))

# 7. Find best F1 threshold

best = df.loc[df["F1 Score"].idxmax()]

print("\nBEST THRESHOLD:", best["Threshold"])
print("BEST F1 SCORE:", best["F1 Score"])

# 8. Save results

os.makedirs("results", exist_ok=True)

df.to_csv(
    "results/lstm_threshold_comparison.csv",
    index=False
)

with open(
    "results/best_lstm_threshold.json",
    "w"
) as file:

    json.dump(
        {"best_threshold": float(best["Threshold"])},
        file,
        indent=4
    )

print("\nThreshold tuning completed!")
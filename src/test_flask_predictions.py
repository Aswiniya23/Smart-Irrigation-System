import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("dataset/weatherAUS_outlier_removed.csv")

X = data.drop(columns=["RainTomorrow"])
y = data["RainTomorrow"]

# Recreate the original train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load tuned Random Forest model
model = joblib.load("models/best_random_forest.pkl")

# Select 5 test records
sample = X_test.head(5)
actual = y_test.loc[sample.index]

# Predict
predictions = model.predict(sample)

print("\nMULTIPLE PREDICTION TESTING")
print("----------------------------")

for i, (actual_value, predicted_value) in enumerate(
    zip(actual, predictions), start=1
):
    actual_label = "Rain" if actual_value == 1 else "No Rain"
    predicted_label = "Rain" if predicted_value == 1 else "No Rain"

    status = "Correct" if actual_value == predicted_value else "Incorrect"

    print(f"\nTest Record {i}")
    print("Actual     :", actual_label)
    print("Predicted  :", predicted_label)
    print("Status     :", status)

print("\nTEST ACCURACY:", accuracy_score(actual, predictions))
print("\nTESTING COMPLETED!")
import pandas as pd
import joblib
import os

from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# Machine Learning Models
models = {
    "Naive Bayes": GaussianNB(),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "SVM": LinearSVC(
        max_iter=5000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        random_state=42
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    )
}

results = []


def train_models(dataset_name):

    print("\n===================================")
    print("DATASET:", dataset_name)
    print("===================================")

    # Load training and testing datasets
    train_data = pd.read_csv(
        f"dataset/model_data/{dataset_name}_train.csv"
    )

    test_data = pd.read_csv(
        f"dataset/model_data/{dataset_name}_test.csv"
    )

    # Separate features and target
    X_train = train_data.drop("RainTomorrow", axis=1)
    y_train = train_data["RainTomorrow"]

    X_test = test_data.drop("RainTomorrow", axis=1)
    y_test = test_data["RainTomorrow"]

    for model_name, model in models.items():

        print("\nTraining:", model_name, flush=True)

        # Train model
        model.fit(X_train, y_train)

        # Predict test data
        predictions = model.predict(X_test)

        # Calculate evaluation metrics
        accuracy = accuracy_score(y_test, predictions)

        precision = precision_score(
            y_test, predictions, zero_division=0
        )

        recall = recall_score(
            y_test, predictions, zero_division=0
        )

        f1 = f1_score(
            y_test, predictions, zero_division=0
        )

        # Calculate ROC AUC based on model type
        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(X_test)[:, 1]

        else:
            scores = model.decision_function(X_test)

        auc = roc_auc_score(y_test, scores)

        # Display results
        print("Accuracy :", round(accuracy, 4))
        print("Precision:", round(precision, 4))
        print("Recall   :", round(recall, 4))
        print("F1 Score :", round(f1, 4))
        print("ROC AUC  :", round(auc, 4))

        # Store results
        results.append({
            "Dataset": dataset_name,
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
            "ROC AUC": auc
        })

        # Save trained model
        model_filename = (
            f"models/{dataset_name}_{model_name.replace(' ', '_')}.pkl"
        )

        joblib.dump(model, model_filename)

        print("Model saved:", model_filename)


# Train using all features
train_models("all_features")

# Train using selected features
train_models("selected_features")


# Create comparison table
results_df = pd.DataFrame(results)

print("\n===================================")
print("FINAL MODEL PERFORMANCE COMPARISON")
print("===================================")

print(results_df.round(4).to_string(index=False))

# Save results
results_df.to_csv(
    "results/model_comparison.csv",
    index=False
)

print("\nModel comparison saved successfully!")

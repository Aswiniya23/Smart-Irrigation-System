import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer

from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


# Load datasets
all_data = pd.read_csv("dataset/weatherAUS_outlier_removed.csv")
selected_data = pd.read_csv("dataset/weatherAUS_selected.csv")


# Separate features and target
datasets = {
    "all_features": all_data,
    "selected_features": selected_data
}


# Define models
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


# 10-fold Stratified Cross Validation
cv = StratifiedKFold(
    n_splits=10,
    shuffle=True,
    random_state=42
)


results = []

for dataset_name, data in datasets.items():

    print("\n===================================")
    print("DATASET:", dataset_name)
    print("===================================")

    X = data.drop("RainTomorrow", axis=1)
    y = data["RainTomorrow"]

    for model_name, classifier in models.items():

        print("\nEvaluating:", model_name)

        # Pipeline prevents transformation leakage between CV folds
        pipeline = Pipeline([
            (
                "quantile",
                QuantileTransformer(
                    n_quantiles=1000,
                    output_distribution="uniform",
                    random_state=42
                )
            ),
            ("classifier", classifier)
        ])

        scores = cross_validate(
            pipeline,
            X,
            y,
            cv=cv,
            scoring=[
                "accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc"
            ],
            n_jobs=1
        )

        accuracy = scores["test_accuracy"].mean()
        precision = scores["test_precision"].mean()
        recall = scores["test_recall"].mean()
        f1 = scores["test_f1"].mean()
        roc_auc = scores["test_roc_auc"].mean()

        print(f"Accuracy : {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall   : {recall:.4f}")
        print(f"F1 Score : {f1:.4f}")
        print(f"ROC AUC  : {roc_auc:.4f}")

        results.append({
            "Dataset": dataset_name,
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
            "ROC AUC": roc_auc
        })


# Save results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/cross_validation_results.csv",
    index=False
)

print("\n===================================")
print("CROSS VALIDATION COMPLETED")
print("===================================")

print(results_df.to_string(index=False))

print("\nResults saved successfully!")
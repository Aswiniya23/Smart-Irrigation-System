import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt

from sklearn.metrics import roc_curve, auc

os.makedirs("results/roc_curves", exist_ok=True)

datasets = [
    "all_features",
    "selected_features"
]

model_names = [
    "Naive_Bayes",
    "Decision_Tree",
    "SVM",
    "Random_Forest",
    "Logistic_Regression"
]

for dataset_name in datasets:

    print("\n===================================")
    print("ROC CURVE:", dataset_name)
    print("===================================")

    test_data = pd.read_csv(
        f"dataset/model_data/{dataset_name}_test.csv"
    )

    X_test = test_data.drop("RainTomorrow", axis=1)
    y_test = test_data["RainTomorrow"]

    plt.figure(figsize=(9, 7))

    for model_name in model_names:

        model = joblib.load(
            f"models/{dataset_name}_{model_name}.pkl"
        )

        # Get prediction scores
        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(X_test)[:, 1]
        else:
            scores = model.decision_function(X_test)

        # Calculate ROC values
        fpr, tpr, thresholds = roc_curve(y_test, scores)

        roc_auc = auc(fpr, tpr)

        print(model_name, "ROC AUC:", round(roc_auc, 4))

        plt.plot(
            fpr,
            tpr,
            label=f"{model_name} (AUC = {roc_auc:.3f})"
        )

    # Random classifier reference line
    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")

    plt.title(f"ROC Curve - {dataset_name}")

    plt.legend(loc="lower right")
    plt.grid()

    plt.savefig(
        f"results/roc_curves/{dataset_name}_roc_curve.png"
    )

    plt.close()

print("\nROC CURVE ANALYSIS COMPLETED!")

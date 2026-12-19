import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

os.makedirs("results/confusion_matrices", exist_ok=True)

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
    print("DATASET:", dataset_name)
    print("===================================")

    test_data = pd.read_csv(
        f"dataset/model_data/{dataset_name}_test.csv"
    )

    X_test = test_data.drop("RainTomorrow", axis=1)
    y_test = test_data["RainTomorrow"]

    for model_name in model_names:

        model_path = (
            f"models/{dataset_name}_{model_name}.pkl"
        )

        model = joblib.load(model_path)

        predictions = model.predict(X_test)

        # Confusion Matrix
        cm = confusion_matrix(y_test, predictions)

        print("\nModel:", model_name)
        print("\nConfusion Matrix:")
        print(cm)

        print("\nClassification Report:")
        print(
            classification_report(
                y_test,
                predictions,
                target_names=["No Rain", "Rain"],
                zero_division=0
            )
        )

        # Save confusion matrix image
        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["No Rain", "Rain"]
        )

        display.plot(cmap="Blues")

        plt.title(f"{dataset_name} - {model_name}")

        plt.savefig(
            f"results/confusion_matrices/{dataset_name}_{model_name}.png"
        )

        plt.close()

print("\nALL CONFUSION MATRICES GENERATED SUCCESSFULLY!")
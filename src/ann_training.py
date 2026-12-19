import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


# --------------------------------
# 1. Load Datasets
# --------------------------------

all_data = pd.read_csv(
    "dataset/weatherAUS_outlier_removed.csv"
)

selected_data = pd.read_csv(
    "dataset/weatherAUS_selected.csv"
)


# --------------------------------
# 2. Prepare Datasets
# --------------------------------

datasets = {
    "all_features": all_data,
    "selected_features": selected_data
}


for name, data in datasets.items():

    print("\nANN TRAINING:", name)
    print("------------------------")

    X = data.drop("RainTomorrow", axis=1)
    y = data["RainTomorrow"]

    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # --------------------------------
    # 3. Create ANN Pipeline
    # --------------------------------

    ann_model = Pipeline([
        (
            "transformer",
            QuantileTransformer(
                n_quantiles=min(1000, len(X_train)),
                output_distribution="uniform",
                random_state=42
            )
        ),

        (
            "ann",
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                solver="adam",
                max_iter=300,
                early_stopping=True,
                n_iter_no_change=15,
                random_state=42
            )
        )
    ])

    # --------------------------------
    # 4. Train ANN
    # --------------------------------

    ann_model.fit(X_train, y_train)

    # --------------------------------
    # 5. Predictions
    # --------------------------------

    y_pred = ann_model.predict(X_test)

    y_probability = ann_model.predict_proba(X_test)[:, 1]

    # --------------------------------
    # 6. Evaluation
    # --------------------------------

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test, y_probability
    )

    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))
    print("ROC AUC  :", round(roc_auc, 4))

    # --------------------------------
    # 7. Save Model
    # --------------------------------

    joblib.dump(
        ann_model,
        f"models/{name}_ANN.pkl"
    )

    print("ANN Model Saved Successfully!")


print("\nANN TRAINING COMPLETED!")
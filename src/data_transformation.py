import pandas as pd
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer

# Create output folder
os.makedirs("dataset/model_data", exist_ok=True)


def prepare_dataset(file_path, dataset_name):

    print("\n================================")
    print(dataset_name)
    print("================================")

    # Load dataset
    data = pd.read_csv(file_path)

    # Separate input and target
    X = data.drop("RainTomorrow", axis=1)
    y = data["RainTomorrow"]

    # Split dataset into training and testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("Original Dataset:", data.shape)
    print("Training Dataset:", X_train.shape)
    print("Testing Dataset:", X_test.shape)

    # Apply Quantile Transformation
    transformer = QuantileTransformer(
        n_quantiles=min(1000, len(X_train)),
        output_distribution="uniform",
        random_state=42
    )

    # Fit only on training data
    X_train_transformed = transformer.fit_transform(X_train)

    # Transform testing data
    X_test_transformed = transformer.transform(X_test)

    # Convert back to DataFrame
    X_train_transformed = pd.DataFrame(
        X_train_transformed,
        columns=X.columns
    )

    X_test_transformed = pd.DataFrame(
        X_test_transformed,
        columns=X.columns
    )

    # Add target column
    X_train_transformed["RainTomorrow"] = y_train.reset_index(drop=True)
    X_test_transformed["RainTomorrow"] = y_test.reset_index(drop=True)

    # Save training and testing datasets
    X_train_transformed.to_csv(
        f"dataset/model_data/{dataset_name}_train.csv",
        index=False
    )

    X_test_transformed.to_csv(
        f"dataset/model_data/{dataset_name}_test.csv",
        index=False
    )

    print("Quantile Transformation Completed!")
    print("Training and Testing datasets saved!")


# Prepare all-feature dataset
prepare_dataset(
    "dataset/weatherAUS_outlier_removed.csv",
    "all_features"
)

# Prepare selected-feature dataset
prepare_dataset(
    "dataset/weatherAUS_selected.csv",
    "selected_features"
)

print("\nALL DATA TRANSFORMATION COMPLETED!")
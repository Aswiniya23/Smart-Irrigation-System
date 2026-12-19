import pandas as pd
import joblib

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)

from sklearn.preprocessing import QuantileTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline


# --------------------------------
# 1. Load Original Dataset
# --------------------------------

data = pd.read_csv(
    "dataset/weatherAUS_outlier_removed.csv"
)

X = data.drop("RainTomorrow", axis=1)
y = data["RainTomorrow"]

print("Original Dataset Shape:", data.shape)


# --------------------------------
# 2. Train-Test Split
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTRAIN-TEST SPLIT")
print("----------------")
print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)


# --------------------------------
# 3. Create Pipeline
# --------------------------------

pipeline = Pipeline([
    (
        "transformer",
        QuantileTransformer(
            n_quantiles=min(1000, len(X_train)),
            output_distribution="uniform",
            random_state=42
        )
    ),

    (
        "classifier",
        RandomForestClassifier(
            random_state=42
        )
    )
])


# --------------------------------
# 4. Hyperparameter Grid
# --------------------------------

param_grid = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [10, 20, None],
    "classifier__min_samples_split": [2, 5],
    "classifier__min_samples_leaf": [1, 2]
}


# --------------------------------
# 5. Cross Validation
# --------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# --------------------------------
# 6. Grid Search
# --------------------------------

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1,
    verbose=2
)

print("\nStarting Hyperparameter Tuning...")

grid_search.fit(X_train, y_train)


# --------------------------------
# 7. Best Parameters
# --------------------------------

print("\nBEST PARAMETERS")
print("----------------")
print(grid_search.best_params_)

print("\nBest Cross Validation ROC AUC:")
print(round(grid_search.best_score_, 4))


# --------------------------------
# 8. Save Best Model
# --------------------------------

best_model = grid_search.best_estimator_

joblib.dump(
    best_model,
    "models/best_random_forest.pkl"
)

print("\nBest Model Saved Successfully!")


# --------------------------------
# 9. Save Tuning Results
# --------------------------------

results = pd.DataFrame(
    grid_search.cv_results_
)

results.to_csv(
    "results/tuned_random_forest_results.csv",
    index=False
)

print("Tuning Results Saved Successfully!")
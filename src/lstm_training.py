import os
import numpy as np
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split

# ==========================================
# 1. REPRODUCIBILITY
# ==========================================

np.random.seed(42)
tf.random.set_seed(42)

# Create required folders
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# ==========================================
# 2. LOAD TRAIN/TEST DATA
# ==========================================

print("Loading LSTM training data...")

data = np.load("dataset/lstm_train_test.npz")

X_train = data["X_train"]
X_test = data["X_test"]

y_train = data["y_train"]
y_test = data["y_test"]

# Validate input shape
if X_train.shape[1:] != (7, 4):
    raise ValueError(
        f"Expected input shape (7, 4), got {X_train.shape[1:]}"
    )

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# ==========================================
# 3. VALIDATION SPLIT
# ==========================================

X_fit, X_val, y_fit, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

print("\nModel Training Data:", X_fit.shape)
print("Validation Data:", X_val.shape)

# ==========================================
# 4. CLASS WEIGHTS
# ==========================================

classes = np.unique(y_fit)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_fit
)

class_weights = dict(zip(classes, weights))

print("\nClass Weights:", class_weights)

# ==========================================
# 5. BUILD LSTM MODEL
# ==========================================

model = Sequential([
    Input(shape=(7, 4)),
    LSTM(64, activation="tanh"),
    Dropout(0.2),
    Dense(32, activation="relu"),
    Dense(1, activation="sigmoid")
])

# ==========================================
# 6. COMPILE MODEL
# ==========================================

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\nLSTM MODEL ARCHITECTURE")
model.summary()

# ==========================================
# 7. EARLY STOPPING
# ==========================================

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

# ==========================================
# 8. TRAIN MODEL
# ==========================================

print("\nStarting LSTM model training...\n")

history = model.fit(
    X_fit,
    y_fit,
    epochs=100,
    batch_size=32,
    validation_data=(X_val, y_val),
    class_weight=class_weights,
    callbacks=[early_stop],
    verbose=1
)

# ==========================================
# 9. SAVE MODEL
# ==========================================

model.save("models/lstm_rainfall_model.keras")

# ==========================================
# 10. SAVE TRAINING HISTORY
# ==========================================

np.savez(
    "results/lstm_training_history.npz",
    accuracy=history.history["accuracy"],
    val_accuracy=history.history["val_accuracy"],
    loss=history.history["loss"],
    val_loss=history.history["val_loss"]
)

# ==========================================
# 11. FINAL SUMMARY
# ==========================================

print("\n====================================")
print("LSTM MODEL TRAINING COMPLETED!")
print("====================================")

print("Input Shape:", X_train.shape[1:])
print("Training Samples:", len(X_fit))
print("Validation Samples:", len(X_val))
print("Testing Samples:", len(X_test))
print("Epochs Completed:", len(history.history["loss"]))

print("\nModel saved:")
print("models/lstm_rainfall_model.keras")

print("\nTraining history saved:")
print("results/lstm_training_history.npz")

print("\n====================================")

import os
import numpy as np
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dropout, Dense
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.utils.class_weight import compute_class_weight

# =====================================
# 1. LOAD TIME-BASED DATA
# =====================================

print("Loading time-based dataset...")

data = np.load("dataset/lstm_time_based_split.npz")

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

X_test = data["X_test"]
y_test = data["y_test"]

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

# =====================================
# 2. CLASS WEIGHTS
# =====================================

print("\nCalculating class weights...")

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = dict(zip(classes, weights))

print("Class weights:", class_weights)

# =====================================
# 3. BUILD LSTM MODEL
# =====================================

print("\nBuilding LSTM model...")

model = Sequential([
    Input(shape=(7, 4)),
    LSTM(64),
    Dropout(0.2),
    Dense(32, activation="relu"),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =====================================
# 4. CALLBACKS
# =====================================

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=5,
    min_lr=0.00001
)

# =====================================
# 5. TRAIN MODEL
# =====================================

print("\nStarting Time-Based LSTM Training...")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=32,
    class_weight=class_weights,
    callbacks=[early_stopping, reduce_lr],
    verbose=1
)

# =====================================
# 6. SAVE NEW MODEL
# =====================================

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

model.save("models/lstm_time_based_model.keras")

np.savez(
    "results/lstm_time_based_training_history.npz",
    loss=history.history["loss"],
    val_loss=history.history["val_loss"],
    accuracy=history.history["accuracy"],
    val_accuracy=history.history["val_accuracy"]
)

# =====================================
# 7. DISPLAY TRAINING RESULTS
# =====================================

print("\n========== TRAINING COMPLETED ==========")

print("Best Validation Accuracy:",
      max(history.history["val_accuracy"]))

print("Best Validation Loss:",
      min(history.history["val_loss"]))

print("\nModel saved successfully!")
print("models/lstm_time_based_model.keras")
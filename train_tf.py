# train_tf.py
import pandas as pd
import numpy as np
import tensorflow as tf
from pathlib import Path

# === 1) Load dataset (expecting UCI heart.csv columns) ===
# Required columns in this exact order:
FEATURES = [
    "age","sex","cp","trestbps","chol","fbs","restecg",
    "thalach","exang","oldpeak","slope","ca","thal"
]
TARGET = "target"

df = pd.read_csv("heart.csv")

# Basic sanity checks
missing_cols = [c for c in FEATURES + [TARGET] if c not in df.columns]
if missing_cols:
    raise ValueError(f"Missing required columns in heart.csv: {missing_cols}")

# Drop rows with any NaNs (simple handling)
df = df[FEATURES + [TARGET]].dropna().copy()

# Cast everything to float for TF (binary/int columns stay okay as floats)
for c in FEATURES + [TARGET]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df = df.dropna()

X = df[FEATURES].values.astype("float32")
y = df[TARGET].values.astype("float32")

# === 2) Train/val split ===
from sklearn.model_selection import train_test_split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# === 3) Build model with a Normalization layer (so no external scaler needed) ===
normalizer = tf.keras.layers.Normalization()
normalizer.adapt(X_train)

model = tf.keras.Sequential([
    tf.keras.Input(shape=(X_train.shape[1],)),
    normalizer,
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(1, activation="sigmoid")  # binary classification
])

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

# === 4) Train ===
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=60,
    batch_size=32,
    verbose=1
)

# === 5) Save model (Keras format) + save feature order next to it ===
model_path = Path("heart_tf.keras")
model.save(model_path)  # single file

# Save feature order so the app knows the exact order
with open("feature_order.txt", "w") as f:
    f.write(",".join(FEATURES))

print("✅ Trained and saved:", model_path)
print("✅ Feature order saved in feature_order.txt")

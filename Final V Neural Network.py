
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import (
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Number of input features
input_features = X_train.shape[1]


# MODEL 1: Simple neural network
def build_model_1():

    model = keras.Sequential([
        layers.Input(shape=(input_features,)),
        layers.Dense(32, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


# MODEL 2: Deeper neural network
def build_model_2():

    model = keras.Sequential([
        layers.Input(shape=(input_features,)),
        layers.Dense(64, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


# MODEL 3: Neural network with dropout
def build_model_3():

    model = keras.Sequential([
        layers.Input(shape=(input_features,)),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


# Early stopping
early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)


# Train and evaluate models
models = {
    "Model 1 - Simple": build_model_1(),
    "Model 2 - Deep": build_model_2(),
    "Model 3 - Dropout": build_model_3()
}

results = {}

for name, model in models.items():

    print("\nTraining:", name)

    history = model.fit(
        X_train,
        y_train,
        validation_split=0.2,
        epochs=50,
        batch_size=32,
        callbacks=[early_stopping],
        verbose=1
    )

    # Predictions
    probabilities = model.predict(X_test).ravel()
    predictions = (probabilities >= 0.5).astype(int)

    # Evaluation metrics
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    auc = roc_auc_score(y_test, probabilities)

    cm = confusion_matrix(y_test, predictions)

    results[name] = {
        "KSI Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": auc,
        "Confusion Matrix": cm,
        "History": history
    }

    print("KSI Recall:", recall)
    print("F1 Score:", f1)
    print("ROC-AUC:", auc)
    print("Confusion Matrix:\n", cm)


# Compare model performance
print("\nFINAL MODEL COMPARISON")

for name, result in results.items():

    print("\n", name)
    print("KSI Recall:", round(result["KSI Recall"], 4))
    print("F1 Score:", round(result["F1 Score"], 4))
    print("ROC-AUC:", round(result["ROC-AUC"], 4))


# Plot confusion matrices
for name, result in results.items():

    plt.figure(figsize=(5, 4))

    sns.heatmap(
        result["Confusion Matrix"],
        annot=True,
        fmt="d",
        cmap="Blues"
    )

    plt.title(name + " - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()


# Plot training and validation loss
for name, result in results.items():

    history = result["History"]

    plt.figure(figsize=(7, 4))

    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")

    plt.title(name + " - Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Binary Cross-Entropy Loss")
    plt.legend()
    plt.show()

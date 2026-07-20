"""
train.py
--------
Trains a simple feedforward neural network (MLP) on the MNIST
handwritten digit dataset and saves the trained model to model.h5.

Architecture:
    Input (784)
      -> Dense(128) -> ReLU
      -> Dense(64)  -> ReLU
      -> Dense(10)  -> Softmax

Run:
    python train.py
"""

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def load_data():
    """Load and preprocess the MNIST dataset."""
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    # Normalize pixel values from [0, 255] -> [0, 1]
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    # Flatten 28x28 images into 784-length vectors
    x_train = x_train.reshape(-1, 28 * 28)
    x_test = x_test.reshape(-1, 28 * 28)

    return (x_train, y_train), (x_test, y_test)


def build_model():
    """Build the MLP architecture described in the project spec."""
    model = keras.Sequential([
        layers.Input(shape=(784,)),
        layers.Dense(128, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_history(history):
    """Plot training accuracy/loss curves and save to images/training_history.png."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(history.history["accuracy"], label="train_accuracy")
    axes[0].plot(history.history["val_accuracy"], label="val_accuracy")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="train_loss")
    axes[1].plot(history.history["val_loss"], label="val_loss")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("images/training_history.png")
    print("Saved training curves to images/training_history.png")


def main():
    print("Loading MNIST dataset...")
    (x_train, y_train), (x_test, y_test) = load_data()
    print(f"Train samples: {x_train.shape[0]}, Test samples: {x_test.shape[0]}")

    print("Building model...")
    model = build_model()
    model.summary()

    print("Training model...")
    history = model.fit(
        x_train,
        y_train,
        epochs=10,
        batch_size=32,
        validation_split=0.1,
    )

    print("Evaluating on test set...")
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
    print(f"Test Accuracy: {test_acc * 100:.2f}%")
    print(f"Test Loss: {test_loss:.4f}")

    model.save("model.h5")
    print("Model saved to model.h5")

    try:
        plot_history(history)
    except Exception as e:
        print(f"Could not plot training history: {e}")


if __name__ == "__main__":
    main()

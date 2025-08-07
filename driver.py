"""
Module to train a 3-5-1 MLP from scratch to predict BMI from gender, height, and weight.
"""

import numpy as np
import pandas as pd

pd.set_option("future.no_silent_downcasting", True)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Sigmoid activation."""
    return 1.0 / (1.0 + np.exp(-x))


def sigmoid_derivative(sig: np.ndarray) -> np.ndarray:
    """Derivative of sigmoid, given sigmoid(x)."""
    return sig * (1.0 - sig)


def load_and_preprocess(path: str):
    """Load BMI data from CSV (no header) and preprocess features."""
    # Read CSV without header; assign columns in order: Gender, Height, Weight, BMI
    df = pd.read_csv(path, header=None, names=["Gender", "Height", "Weight", "BMI"])

    # Map gender strings to floats (e.g., Male->0.1, Female->0.2)
    df["Gender"] = df["Gender"].replace({"Male": 0.1, "Female": 0.2})

    # Scale numeric features
    df["Height"] = df["Height"] / 1000.0
    df["Weight"] = df["Weight"] / 100.0
    df["BMI"] = df["BMI"] / 10.0

    # Convert to numpy arrays
    features = df[["Gender", "Height", "Weight"]].to_numpy(dtype=float)
    targets = df["BMI"].to_numpy(dtype=float).reshape(-1, 1)
    return features, targets


def train_mlp(
    features: np.ndarray,
    targets: np.ndarray,
    hidden_dim: int,
    learning_rate: float,
    epochs: int,
) -> np.ndarray:
    """Train a 3-5-1 MLP using sigmoid activations and backpropagation."""
    np.random.seed(6420061)
    w1 = np.random.randn(features.shape[1], hidden_dim)
    b1 = np.zeros((1, hidden_dim))
    w2 = np.random.randn(hidden_dim, 1)
    b2 = np.zeros((1, 1))
    y_pred = np.zeros_like(targets)

    for epoch in range(epochs):
        a_hidden = sigmoid(features.dot(w1) + b1)
        y_pred = sigmoid(a_hidden.dot(w2) + b2)

        # Mean squared error loss
        loss = np.mean((y_pred - targets) ** 2)

        # Backpropagation
        delta_output = (
            (y_pred - targets) * sigmoid_derivative(y_pred) * (2 / targets.shape[0])
        )
        delta_hidden = delta_output.dot(w2.T) * sigmoid_derivative(a_hidden)

        # Update weights and biases inline
        w2 -= learning_rate * a_hidden.T.dot(delta_output)
        b2 -= learning_rate * np.sum(delta_output, axis=0, keepdims=True)
        w1 -= learning_rate * features.T.dot(delta_hidden)
        b1 -= learning_rate * np.sum(delta_hidden, axis=0, keepdims=True)

        if epoch % 1000 == 0:
            print(f"Epoch {epoch}/{epochs}, Loss: {loss:.6f}")

    return y_pred


def main():
    """Run training and display sample results."""
    # Update path to your CSV file (e.g., 'bmi.csv' or 'bmi (2).csv')
    features, targets = load_and_preprocess("bmi.csv")

    # Hyperparameters
    hidden_dim = 5
    learning_rate = 0.5
    epochs = 10000

    y_pred = train_mlp(features, targets, hidden_dim, learning_rate, epochs)

    # Display sample predictions scaled back to BMI
    print("\nSample Predictions (BMI scale):")
    for i in range(min(10, y_pred.shape[0])):
        pred = y_pred[i, 0] * 10.0
        actual = targets[i, 0] * 10.0
        print(f"Predicted: {pred:.2f}, Actual: {actual:.2f}")


if __name__ == "__main__":
    main()

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

# Settings
EPOCHS = 15
BATCH_SIZE = 128
LEARNING_RATE = 0.05
HIDDEN_SIZE = 128
L2_LAMBDA = 0.001
DROPOUT_RATE = 0.2


# Load MNIST dataset
def load_data():
    print("Loading MNIST...")

    mnist = fetch_openml("mnist_784", version=1, as_frame=False)

    X = mnist.data[:12000].astype(np.float32) / 255.0
    y = mnist.target[:12000].astype(np.int64)

    Y = np.eye(10)[y]

    return train_test_split(
        X, Y, test_size=0.2, random_state=42
    )


class NeuralNetwork:

    def __init__(self, l2=0, dropout=0):
        self.l2 = l2
        self.dropout = dropout

        self.W1 = np.random.randn(784, HIDDEN_SIZE) * np.sqrt(2 / 784)
        self.b1 = np.zeros((1, HIDDEN_SIZE))

        self.W2 = np.random.randn(HIDDEN_SIZE, 10) * np.sqrt(2 / HIDDEN_SIZE)
        self.b2 = np.zeros((1, 10))

    def forward(self, X, training=False):

        self.z1 = X @ self.W1 + self.b1
        self.a1 = np.maximum(0, self.z1)

        self.mask = None

        if training and self.dropout > 0:
            keep_prob = 1 - self.dropout

            self.mask = (
                np.random.rand(*self.a1.shape) < keep_prob
            )

            self.a1 = self.a1 * self.mask / keep_prob

        self.z2 = self.a1 @ self.W2 + self.b2

        exp = np.exp(self.z2 - np.max(self.z2, axis=1, keepdims=True))
        self.output = exp / np.sum(exp, axis=1, keepdims=True)

        return self.output

    def calculate_loss(self, Y, probs):

        m = Y.shape[0]

        loss = -np.sum(Y * np.log(probs + 1e-9)) / m

        l2_loss = self.l2 / (2 * m) * (
            np.sum(self.W1 ** 2) + np.sum(self.W2 ** 2)
        )

        return loss + l2_loss

    def backward(self, X, Y):

        m = X.shape[0]

        dz2 = (self.output - Y) / m

        dW2 = self.a1.T @ dz2 + (self.l2 / m) * self.W2
        db2 = np.sum(dz2, axis=0, keepdims=True)

        da1 = dz2 @ self.W2.T

        if self.mask is not None:
            da1 = da1 * self.mask / (1 - self.dropout)

        dz1 = da1 * (self.z1 > 0)

        dW1 = X.T @ dz1 + (self.l2 / m) * self.W1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        self.W1 -= LEARNING_RATE * dW1
        self.b1 -= LEARNING_RATE * db1

        self.W2 -= LEARNING_RATE * dW2
        self.b2 -= LEARNING_RATE * db2

    def train(self, X, Y):

        for epoch in range(EPOCHS):

            indices = np.random.permutation(len(X))
            X = X[indices]
            Y = Y[indices]

            for i in range(0, len(X), BATCH_SIZE):

                batch_X = X[i:i + BATCH_SIZE]
                batch_Y = Y[i:i + BATCH_SIZE]

                self.forward(batch_X, training=True)
                self.backward(batch_X, batch_Y)

            train_loss, train_acc = self.evaluate(X, Y)

            print(
                f"Epoch {epoch + 1}/{EPOCHS} "
                f"Loss: {train_loss:.4f} "
                f"Accuracy: {train_acc:.4f}"
            )

    def evaluate(self, X, Y):

        probs = self.forward(X)

        loss = self.calculate_loss(Y, probs)

        predictions = np.argmax(probs, axis=1)
        actual = np.argmax(Y, axis=1)

        accuracy = np.mean(predictions == actual)

        return loss, accuracy


# Compare experiments
def run_experiment(name, l2, dropout, X_train, Y_train, X_val, Y_val):

    print("\nTraining:", name)

    model = NeuralNetwork(l2, dropout)

    history = {
        "train_loss": [],
        "val_loss": []
    }

    for epoch in range(EPOCHS):

        indices = np.random.permutation(len(X_train))

        X = X_train[indices]
        Y = Y_train[indices]

        for i in range(0, len(X), BATCH_SIZE):

            batch_X = X[i:i + BATCH_SIZE]
            batch_Y = Y[i:i + BATCH_SIZE]

            model.forward(batch_X, training=True)
            model.backward(batch_X, batch_Y)

        train_loss, _ = model.evaluate(X_train, Y_train)
        val_loss, _ = model.evaluate(X_val, Y_val)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(
            f"Epoch {epoch + 1}: "
            f"Train Loss={train_loss:.4f}, "
            f"Validation Loss={val_loss:.4f}"
        )

    return history


# Main
X_train, X_val, Y_train, Y_val = load_data()

experiments = {
    "Baseline": (0, 0),
    "L2": (L2_LAMBDA, 0),
    "Dropout": (0, DROPOUT_RATE),
    "L2 + Dropout": (L2_LAMBDA, DROPOUT_RATE)
}

results = {}

for name, (l2, dropout) in experiments.items():

    results[name] = run_experiment(
        name, l2, dropout,
        X_train, Y_train,
        X_val, Y_val
    )


# Plot learning curves
plt.figure(figsize=(10, 6))

for name, history in results.items():

    plt.plot(history["train_loss"], label=name + " Train")
    plt.plot(history["val_loss"], linestyle="--", label=name + " Validation")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("L2 Regularization and Dropout Comparison")

plt.legend()
plt.grid()
plt.show()

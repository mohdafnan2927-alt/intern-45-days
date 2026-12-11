import numpy as np
from sklearn.datasets import fetch_openml

# Load MNIST Dataset
print("Loading MNIST dataset...")

mnist = fetch_openml(
    "mnist_784",
    version=1,
    as_frame=False
)

X = mnist.data.astype(np.float32)
y = mnist.target.astype(np.int64)

# Use only 12000 samples
np.random.seed(42)

indices = np.random.permutation(len(X))[:12000]

X = X[indices]
y = y[indices]

# Normalize pixel values
X = X / 255.0

# Train-Test Split
X_train = X[:10000]
y_train = y[:10000]

X_test = X[10000:]
y_test = y[10000:]

# One-hot Encoding
def one_hot(y, classes=10):
    encoded = np.zeros((len(y), classes))
    encoded[np.arange(len(y)), y] = 1
    return encoded


Y_train = one_hot(y_train)


# Network Architecture
input_size = 784
hidden_size = 128
output_size = 10

learning_rate = 0.01
epochs = 10
batch_size = 128

# Weight Initialization
W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2 / input_size)
b1 = np.zeros((1, hidden_size))

W2 = np.random.randn(hidden_size, output_size) * np.sqrt(2 / hidden_size)
b2 = np.zeros((1, output_size))


# Activation Functions
def relu(x):
    return np.maximum(0, x)


def relu_derivative(x):
    return (x > 0).astype(float)


def softmax(x):
    exp_values = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)


# Training
for epoch in range(epochs):

    # Shuffle training data
    permutation = np.random.permutation(len(X_train))

    X_train = X_train[permutation]
    Y_train = Y_train[permutation]

    total_loss = 0

    # Mini-batch training
    for i in range(0, len(X_train), batch_size):

        X_batch = X_train[i:i + batch_size]
        Y_batch = Y_train[i:i + batch_size]

        m = X_batch.shape[0]

        # FORWARD PROPAGATION

        Z1 = np.dot(X_batch, W1) + b1
        A1 = relu(Z1)

        Z2 = np.dot(A1, W2) + b2
        A2 = softmax(Z2)

        # Calculate Loss
        loss = -np.sum(Y_batch * np.log(A2 + 1e-8)) / m

        total_loss += loss

        # BACKPROPAGATION

        dZ2 = A2 - Y_batch

        dW2 = np.dot(A1.T, dZ2) / m
        db2 = np.sum(dZ2, axis=0, keepdims=True) / m

        dA1 = np.dot(dZ2, W2.T)

        dZ1 = dA1 * relu_derivative(Z1)

        dW1 = np.dot(X_batch.T, dZ1) / m
        db1 = np.sum(dZ1, axis=0, keepdims=True) / m

        # GRADIENT DESCENT

        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2

        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1

    # Calculate Training Accuracy
    Z1 = np.dot(X_train, W1) + b1
    A1 = relu(Z1)

    Z2 = np.dot(A1, W2) + b2
    predictions = np.argmax(softmax(Z2), axis=1)

    accuracy = np.mean(predictions == y_train)

    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Loss: {total_loss / len(X_train) * batch_size:.4f} | "
        f"Accuracy: {accuracy * 100:.2f}%"
    )


# TESTING
Z1 = np.dot(X_test, W1) + b1
A1 = relu(Z1)

Z2 = np.dot(A1, W2) + b2
A2 = softmax(Z2)

predictions = np.argmax(A2, axis=1)

test_accuracy = np.mean(predictions == y_test)

print("\nFinal Test Results")
print("-------------------")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# Display some predictions
print("\nSample Predictions:")

for i in range(10):
    print(
        f"Actual: {y_test[i]} | "
        f"Predicted: {predictions[i]}"
    )

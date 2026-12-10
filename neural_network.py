import numpy as np

# XOR Dataset
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([
    [0],
    [1],
    [1],
    [0]
])

# Hyperparameters
input_size = 2
hidden_size = 4
output_size = 1

learning_rate = 0.1
epochs = 10000

np.random.seed(42)

# Weight and Bias Initialization
W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2 / input_size)
b1 = np.zeros((1, hidden_size))

W2 = np.random.randn(hidden_size, output_size) * 0.1
b2 = np.zeros((1, output_size))


# Activation Functions
def relu(x):
    return np.maximum(0, x)


def relu_derivative(x):
    return (x > 0).astype(float)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))


# Training Loop
for epoch in range(epochs):

    # FORWARD PROPAGATION

    # Input -> Hidden Layer
    Z1 = np.dot(X, W1) + b1
    A1 = relu(Z1)

    # Hidden -> Output Layer
    Z2 = np.dot(A1, W2) + b2
    A2 = sigmoid(Z2)

    # Calculate Binary Cross Entropy Loss
    m = X.shape[0]

    loss = -np.mean(
        y * np.log(A2 + 1e-8) +
        (1 - y) * np.log(1 - A2 + 1e-8)
    )

    # BACKPROPAGATION

    # Output Layer Gradients
    dZ2 = A2 - y

    dW2 = np.dot(A1.T, dZ2) / m
    db2 = np.sum(dZ2, axis=0, keepdims=True) / m

    # Hidden Layer Gradients
    dA1 = np.dot(dZ2, W2.T)

    dZ1 = dA1 * relu_derivative(Z1)

    dW1 = np.dot(X.T, dZ1) / m
    db1 = np.sum(dZ1, axis=0, keepdims=True) / m

    # GRADIENT DESCENT

    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

    if epoch % 1000 == 0:
        print(f"Epoch {epoch}, Loss: {loss:.4f}")


# TESTING THE MODEL

print("\nFinal Predictions:")

Z1 = np.dot(X, W1) + b1
A1 = relu(Z1)

Z2 = np.dot(A1, W2) + b2
predictions = sigmoid(Z2)

for i in range(len(X)):
    print(
        f"Input: {X[i]} "
        f"Prediction: {predictions[i][0]:.4f} "
        f"Class: {int(predictions[i][0] >= 0.5)} "
        f"Actual: {y[i][0]}"
    )

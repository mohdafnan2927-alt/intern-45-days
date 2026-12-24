```python
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import csv
import os

# Configuration
BATCH_SIZE = 128
EPOCHS = 15
LEARNING_RATE = 0.001

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Load dataset
transform = transforms.ToTensor()

train_dataset = torchvision.datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

test_dataset = torchvision.datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_loader = torch.utils.data.DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# Neural Network
class NeuralNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.network(x)


model = NeuralNetwork().to(device)

print(model)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# Training function
def train():

    model.train()

    total_loss = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)


# Testing function
def test():

    model.eval()

    correct = 0
    total = 0
    total_loss = 0

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item()

            predictions = torch.argmax(outputs, dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    accuracy = 100 * correct / total

    return total_loss / len(test_loader), accuracy


# Experiment log
experiment_log = "outputs/experiment_log.csv"

with open(experiment_log, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Epoch",
        "Optimizer",
        "Learning Rate",
        "Batch Size",
        "Train Loss",
        "Test Loss",
        "Test Accuracy"
    ])


# Training loop
train_losses = []
test_losses = []
test_accuracies = []

for epoch in range(EPOCHS):

    train_loss = train()

    test_loss, accuracy = test()

    train_losses.append(train_loss)
    test_losses.append(test_loss)
    test_accuracies.append(accuracy)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Test Loss: {test_loss:.4f} "
        f"Accuracy: {accuracy:.2f}%"
    )

    with open(experiment_log, "a", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            epoch + 1,
            "Adam",
            LEARNING_RATE,
            BATCH_SIZE,
            round(train_loss, 4),
            round(test_loss, 4),
            round(accuracy, 2)
        ])


# Save trained model
torch.save(
    model.state_dict(),
    "outputs/mnist_model.pth"
)


# Loss graph
plt.figure(figsize=(8, 5))

plt.plot(train_losses, label="Training Loss")
plt.plot(test_losses, label="Testing Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("MNIST Loss Comparison")

plt.legend()
plt.grid()

plt.savefig("outputs/loss_comparison.png")
plt.show()


# Accuracy graph
plt.figure(figsize=(8, 5))

plt.plot(test_accuracies, label="Testing Accuracy")

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("MNIST Testing Accuracy")

plt.legend()
plt.grid()

plt.savefig("outputs/accuracy.png")
plt.show()


print("\nTraining completed successfully!")
print("Model saved!")
print("Experiment log saved!")
```

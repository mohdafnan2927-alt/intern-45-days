import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import torchvision
import torchvision.transforms as transforms

# Model architecture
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


# Load trained model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = NeuralNetwork().to(device)
model.load_state_dict(
    torch.load("outputs/mnist_model.pth", map_location=device)
)
model.eval()

# Load MNIST test dataset
dataset = torchvision.datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transforms.ToTensor()
)

# Find a correctly classified image
for image, label in dataset:
    image = image.unsqueeze(0).to(device)
    image.requires_grad_(True)

    output = model(image)
    prediction = output.argmax(dim=1).item()

    if prediction == label:
        break

# Calculate saliency map
model.zero_grad()

score = output[0, prediction]
score.backward()

saliency = image.grad.abs().squeeze().detach().cpu()

# Normalize saliency
saliency = saliency / (saliency.max() + 1e-8)

# Display results
original_image = image.detach().cpu().squeeze()

plt.figure(figsize=(10, 4))

plt.subplot(1, 3, 1)
plt.imshow(original_image, cmap="gray")
plt.title(f"Original Image: {label}")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(saliency, cmap="hot")
plt.title("Saliency Map")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(original_image, cmap="gray")
plt.imshow(saliency, cmap="hot", alpha=0.6)
plt.title("Highlighted Features")
plt.axis("off")

plt.tight_layout()

# Save result
plt.savefig("outputs/saliency_map.png")
plt.show()

print("Actual Label:", label)
print("Predicted Label:", prediction)
print("Saliency map saved successfully!")

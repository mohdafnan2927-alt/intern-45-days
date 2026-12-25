import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Same architecture as train.py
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
model = NeuralNetwork().to(device)
model.load_state_dict(
    torch.load("outputs/mnist_model.pth", map_location=device, weights_only=True)
)
model.eval()

# Load MNIST test dataset
test_dataset = torchvision.datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transforms.ToTensor()
)

criterion = nn.CrossEntropyLoss()

# FGSM attack
def fgsm_attack(image, epsilon, gradient):
    perturbation = epsilon * gradient.sign()
    adversarial_image = image + perturbation
    return torch.clamp(adversarial_image, 0, 1)


epsilon = 0.25

# Find an image that the attack successfully misclassifies
for image, label in test_dataset:

    image = image.unsqueeze(0).to(device)
    label = torch.tensor([label]).to(device)

    image.requires_grad = True

    output = model(image)
    original_prediction = output.argmax(dim=1).item()

    if original_prediction != label.item():
        continue

    model.zero_grad()

    loss = criterion(output, label)
    loss.backward()

    gradient = image.grad.data

    adversarial_image = fgsm_attack(image, epsilon, gradient)

    with torch.no_grad():
        adversarial_output = model(adversarial_image)
        adversarial_prediction = adversarial_output.argmax(dim=1).item()

    if adversarial_prediction != label.item():
        break

# Display results
print("Actual label:", label.item())
print("Original prediction:", original_prediction)
print("Adversarial prediction:", adversarial_prediction)
print("Epsilon:", epsilon)

# Save visualization
plt.figure(figsize=(10, 3))

plt.subplot(1, 3, 1)
plt.imshow(image.detach().cpu().squeeze(), cmap="gray")
plt.title(f"Original: {original_prediction}")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(adversarial_image.detach().cpu().squeeze(), cmap="gray")
plt.title(f"Adversarial: {adversarial_prediction}")
plt.axis("off")

plt.subplot(1, 3, 3)
difference = adversarial_image.detach() - image.detach()
plt.imshow(difference.cpu().squeeze(), cmap="gray")
plt.title("Perturbation")
plt.axis("off")

plt.tight_layout()
plt.savefig("outputs/fgsm_example.png")
plt.show()

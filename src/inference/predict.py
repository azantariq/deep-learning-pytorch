import torch
import matplotlib.pyplot as plt

from torchvision import datasets
from torchvision.transforms import ToTensor

from src.models.mnist_model import NeuralNetwork

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = NeuralNetwork().to(device)

model.load_state_dict(
    torch.load("saved_models/mnist_model.pth")
)

model.eval()

test_dataset = datasets.MNIST(
    root="data",
    train=False,
    download=True,
    transform=ToTensor()
)

image, label = test_dataset[0]

image = image.to(device)

with torch.no_grad():

    output = model(image.unsqueeze(0))

prediction = torch.argmax(output, 1)

plt.imshow(image.squeeze(), cmap="gray")

plt.title(
    f"Prediction: {prediction.item()} | Actual: {label}"
)

plt.show()
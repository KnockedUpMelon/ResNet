import torch
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from PIL import Image

# Reuse the model definitions and settings from your training script
from ResNetTraining import ARCHS, ARCH, CIFAR_STEM, NUM_CLASSES

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def load_model(device):
    model = ARCHS[ARCH](img_channels=3, num_classes=NUM_CLASSES, cifar_stem=CIFAR_STEM)
    model.load_state_dict(torch.load(f"{ARCH}_cifar10_bestV2.pt", map_location=device))
    return model.to(device).eval()


@torch.no_grad()
def evaluate_testset(model, device):
    """Overall and per-class accuracy on the 10,000 CIFAR-10 test images."""
    testset = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)
    loader = torch.utils.data.DataLoader(testset, batch_size=100, shuffle=False)

    correct = torch.zeros(NUM_CLASSES)
    total = torch.zeros(NUM_CLASSES)
    for inputs, labels in loader:
        preds = model(inputs.to(device)).argmax(1).cpu()
        for label, pred in zip(labels, preds):
            total[label] += 1
            correct[label] += int(label == pred)

    print(f"Overall accuracy: {100 * correct.sum() / total.sum():.2f}%\n")
    for i, name in enumerate(CLASSES):
        print(f"{name:12s} {100 * correct[i] / total[i]:.1f}%")


@torch.no_grad()
def show_predictions(model, device, n=12):
    """Save a grid of test images with predicted vs true labels."""
    testset = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)
    plt.figure(figsize=(12, 6))
    for i in range(n):
        img, label = testset[i]
        probs = torch.softmax(model(img.unsqueeze(0).to(device)), dim=1)[0]
        conf, pred = probs.max(0)

        # Undo normalization so the image displays correctly
        shown = img * torch.tensor(STD).view(3, 1, 1) + torch.tensor(MEAN).view(3, 1, 1)
        plt.subplot(3, 4, i + 1)
        plt.imshow(shown.permute(1, 2, 0).clamp(0, 1))
        color = "green" if pred.item() == label else "red"
        plt.title(f"{CLASSES[pred]} ({conf:.0%})\ntrue: {CLASSES[label]}", color=color, fontsize=9)
        plt.axis("off")
    plt.tight_layout()
    plt.savefig("predictions.png", dpi=120)
    plt.show()


@torch.no_grad()
def predict_image(model, device, path):
    """Classify your own image file. It is resized to 32x32, so use simple, centered subjects."""
    img = Image.open(path).convert("RGB").resize((32, 32))
    probs = torch.softmax(model(transform(img).unsqueeze(0).to(device)), dim=1)[0]
    top = probs.topk(3)
    for p, idx in zip(top.values, top.indices):
        print(f"{CLASSES[idx]:12s} {p:.1%}")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(device)

    evaluate_testset(model, device)
    show_predictions(model, device)

    # predict_image(model, device, "my_photo.jpg")   # uncomment to try your own image


if __name__ == "__main__":
    main()
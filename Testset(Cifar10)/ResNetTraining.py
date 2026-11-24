import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from torchinfo import summary
from tqdm import tqdm

# ----------------------------- Config -----------------------------
ARCH = "resnet50"        # resnet18, resnet34, resnet50, resnet101, resnet152
NUM_CLASSES = 10         # CIFAR-10
NUM_EPOCHS = 10
BATCH_SIZE = 128
LR = 0.1
WEIGHT_DECAY = 5e-4
CIFAR_STEM = False       # True = 3x3 stride-1 stem, no maxpool (better accuracy on 32x32, ~16x slower)
NUM_WORKERS = 2
# -------------------------------------------------------------------


class BasicBlock(nn.Module):
    """Two 3x3 convs. Used by ResNet18 and ResNet34."""
    expansion = 1

    def __init__(self, in_channels, out_channels, identity_downsample=None, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.identity_downsample = identity_downsample

    def forward(self, x):
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        if self.identity_downsample is not None:
            identity = self.identity_downsample(identity)

        out = out + identity
        return self.relu(out)


class Bottleneck(nn.Module):
    """1x1 -> 3x3 -> 1x1 with 4x channel expansion. Used by ResNet50 and deeper."""
    expansion = 4

    def __init__(self, in_channels, out_channels, identity_downsample=None, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv3 = nn.Conv2d(out_channels, out_channels * self.expansion, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.identity_downsample = identity_downsample

    def forward(self, x):
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))

        if self.identity_downsample is not None:
            identity = self.identity_downsample(identity)

        out = out + identity
        return self.relu(out)


class ResNet(nn.Module):
    def __init__(self, block, layers, image_channels, num_classes, cifar_stem=False):
        super().__init__()
        self.in_channels = 64

        if cifar_stem:
            self.conv1 = nn.Conv2d(image_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
            self.maxpool = nn.Identity()
        else:
            self.conv1 = nn.Conv2d(image_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        self.layer1 = self._make_layer(block, layers[0], out_channels=64, stride=1)
        self.layer2 = self._make_layer(block, layers[1], out_channels=128, stride=2)
        self.layer3 = self._make_layer(block, layers[2], out_channels=256, stride=2)
        self.layer4 = self._make_layer(block, layers[3], out_channels=512, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

    def _make_layer(self, block, num_blocks, out_channels, stride):
        identity_downsample = None
        out_ch = out_channels * block.expansion

        if stride != 1 or self.in_channels != out_ch:
            identity_downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

        layers = [block(self.in_channels, out_channels, identity_downsample, stride)]
        self.in_channels = out_ch

        for _ in range(num_blocks - 1):
            layers.append(block(self.in_channels, out_channels))

        return nn.Sequential(*layers)


def ResNet18(img_channels=3, num_classes=1000, cifar_stem=False):
    return ResNet(BasicBlock, [2, 2, 2, 2], img_channels, num_classes, cifar_stem)

def ResNet34(img_channels=3, num_classes=1000, cifar_stem=False):
    return ResNet(BasicBlock, [3, 4, 6, 3], img_channels, num_classes, cifar_stem)

def ResNet50(img_channels=3, num_classes=1000, cifar_stem=False):
    return ResNet(Bottleneck, [3, 4, 6, 3], img_channels, num_classes, cifar_stem)

def ResNet101(img_channels=3, num_classes=1000, cifar_stem=False):
    return ResNet(Bottleneck, [3, 4, 23, 3], img_channels, num_classes, cifar_stem)

def ResNet152(img_channels=3, num_classes=1000, cifar_stem=False):
    return ResNet(Bottleneck, [3, 8, 36, 3], img_channels, num_classes, cifar_stem)

ARCHS = {
    "resnet18": ResNet18,
    "resnet34": ResNet34,
    "resnet50": ResNet50,
    "resnet101": ResNet101,
    "resnet152": ResNet152,
}


def shape_test():
    """Quick sanity check: output shape and parameter count for every variant."""
    for name, fn in ARCHS.items():
        net = fn()
        y = net(torch.randn(2, 3, 224, 224))
        params = sum(p.numel() for p in net.parameters())
        print(f"{name:10s} output {tuple(y.shape)}  params {params:,}")


def get_loaders():
    mean, std = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)

    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    trainset = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=transform_train)
    testset = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=transform_test)

    trainloader = torch.utils.data.DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True)
    testloader = torch.utils.data.DataLoader(testset, batch_size=100, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True)
    return trainloader, testloader


def train_one_epoch(model, loader, criterion, optimizer, device, epoch, num_epochs):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    pbar = tqdm(loader, desc=f"Epoch {epoch + 1}/{num_epochs} [train]")
    for inputs, labels in pbar:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        correct += outputs.argmax(1).eq(labels).sum().item()
        total += labels.size(0)

        pbar.set_postfix(loss=f"{running_loss / total:.3f}", acc=f"{100.0 * correct / total:.1f}%")

    return running_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0

    for inputs, labels in tqdm(loader, desc="           [test] ", leave=False):
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        outputs = model(inputs)
        correct += outputs.argmax(1).eq(labels).sum().item()
        total += labels.size(0)

    return 100.0 * correct / total


def plot_history(train_losses, train_accs, test_accs):
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="Train loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Training loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label="Train accuracy")
    plt.plot(test_accs, label="Test accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy (%)")
    plt.title("Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=120)
    plt.show()


def main():
    shape_test()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    #device = "cpu"
    print(f"\nTraining {ARCH} on {device}")

    model = ARCHS[ARCH](img_channels=3, num_classes=NUM_CLASSES, cifar_stem=CIFAR_STEM).to(device)
    summary(model, input_size=(1, 3, 32, 32), depth=2)

    trainloader, testloader = get_loaders()

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

    train_losses, train_accs, test_accs = [], [], []
    best_acc = 0.0

    for epoch in range(NUM_EPOCHS):
        train_loss, train_acc = train_one_epoch(model, trainloader, criterion, optimizer, device, epoch, NUM_EPOCHS)
        test_acc = evaluate(model, testloader, device)
        scheduler.step()

        train_losses.append(train_loss)
        train_accs.append(train_acc)
        test_accs.append(test_acc)

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), f"{ARCH}_cifar10_best.pt")

        print(f"Epoch [{epoch + 1}/{NUM_EPOCHS}] "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | Test Acc: {test_acc:.2f}%")

    print(f"\nBest test accuracy: {best_acc:.2f}%")
    plot_history(train_losses, train_accs, test_accs)


if __name__ == "__main__":
    main()
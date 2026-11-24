import time
import torch
from ResNetTraining import ResNet18, get_loaders

def main():
    print("torch:", torch.__version__)
    print("cuda available:", torch.cuda.is_available())
    print("arch list:", torch.cuda.get_arch_list())
    print("cpu threads:", torch.get_num_threads())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        print("gpu:", torch.cuda.get_device_name(0))

    # 1. Data loading only
    trainloader, _ = get_loaders()
    it = iter(trainloader)
    next(it)  # warm up workers
    t = time.time()
    for _ in range(50):
        next(it)
    print(f"data : {(time.time() - t) / 50 * 1000:.0f} ms/batch")

    # 2. Model only, on random data
    model = ResNet18(3, 10).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    crit = torch.nn.CrossEntropyLoss()
    x = torch.randn(128, 3, 32, 32, device=device)
    y = torch.randint(0, 10, (128,), device=device)

    def step():
        opt.zero_grad()
        crit(model(x), y).backward()
        opt.step()

    for _ in range(5):
        step()
    if device == "cuda":
        torch.cuda.synchronize()
    t = time.time()
    for _ in range(30):
        step()
    if device == "cuda":
        torch.cuda.synchronize()
    print(f"model: {(time.time() - t) / 30 * 1000:.0f} ms/batch on {device}")

if __name__ == "__main__":
    main()
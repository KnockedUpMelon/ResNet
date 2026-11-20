#https://www.youtube.com/watch?v=7nidEDz2Ysk&t=77s

from torchvision.transforms import v2
import torch

transform_train = v2.Compose([
    v2.Resize((224,224)),
    v2.RandomHorizontalFlip(p=0.5),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

transform_test = v2.Compose([
    v2.Resize((224,224)),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

from torchvision import datasets

train_dir = "/content/data/emirhan_human_dataset/datasets/human_data/train_data"
test_dir = "/content/data/emirhan_human_dataset/datasets/human_data/test_data"

train_data = datasets.ImageFolder(root=train_dir, transform=transform_train, target_transform=None)
test_data = datasets.ImageFolder(root=test_dir, transform=transform_test, target_transform=None)

train_data, test_data



from torch.utils.data import DataLoader
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
test_loader = DataLoader(test_data, batch_size=32, shuffle=False)

from torchvision import models
model = models.resnet18(weights="IMAGENET1K_V1")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from torchinfo import summary

summary(model, input_size=(32, 3, 224, 224))

len(train_data.classes)

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

img = Image.open("/content/data/emirhan_human_dataset/datasets/human_data/train_data/calling/images_083.jpg")
imgplot = plt.imshow(img)
plt.show()

img = Image.open("/content/data/emirhan_human_dataset/datasets/human_data/train_data/calling/images_083.jpg")
img = transform_train(img)
img = img.permute(1,2,0 )
plt.imshow(img)

from torch import nn
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, len(train_data.classes))
model = model.to(device)

img = Image.open("/content/data/emirhan_human_dataset/datasets/human_data/train_data/calling/images_083.jpg")
img = transform_train(img)
img = img.to(device)

model.eval()
with torch.inference_mode():
  y_preds = model(img.unsqueeze(dim=0))
  y_preds = torch.softmax(y_preds, dim=1)
  y_preds = torch.argmax(y_preds, dim=1)

print(y_preds)

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(params=model.parameters(), lr=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.1, patience=2)

def accuracy_fn(y_true, y_pred):
  correct = torch.eq(y_true, y_pred).sum().item()
  acc = (correct / len(y_pred)) * 100
  return acc

def train_model(model, train_loader, loss_fn, optimizer):
  model.train()
  running_loss = 0
  acc = 0

  for batch, (X,y) in enumerate(train_loader):
    X, y = X.to(device), y.to(device)
    y_pred = model(X)
    loss = loss_fn(y_pred, y)
    running_loss += loss.item()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    acc += accuracy_fn(y, y_pred.argmax(dim=1))

  acc /= len(train_loader)
  running_loss /= len(train_loader)
  return running_loss, acc

def test_model(model, loss_fn, test_loader, scheduler):
  model.eval()
  test_loss = 0
  test_acc = 0

  with torch.inference_mode():
    for batch, (X,y) in enumerate(test_loader):
      X, y = X.to(device), y.to(device)
      y_pred = model(X)
      loss = loss_fn(y_pred, y)
      test_loss += loss.item()
      test_acc += accuracy_fn(y_pred=y_pred.argmax(dim=1), y_true=y)

    test_acc /= len(test_loader)
    test_loss /= len(test_loader)
    scheduler.step(test_loss)

  return test_loss, test_acc

import time

epochs = 10
start = time.time()
for epoch in range(epochs):
  train_loss, train_acc = train_model(model=model, loss_fn=loss_fn, optimizer=optimizer, train_loader=train_loader)
  test_loss, test_acc = test_model(model=model, loss_fn=loss_fn, test_loader=test_loader, scheduler=scheduler)
  print(f"Epoch: {epoch} | Train loss: {train_loss} | Train acc {train_acc} | Test loss {test_loss} | Test acc {test_acc}")
end = time.time()
print(f"Time taken: {end-start}")

img = Image.open("/content/data/emirhan_human_dataset/datasets/human_data/test_data/drinking/images_063 (4).jpg")

model.eval()
img = transform_test(img)
img = img.to(device)

with torch.inference_mode():
  y_preds = model(img.unsqueeze(dim=0))
  y_preds = torch.softmax(y_preds, dim=1)
  y_preds = torch.argmax(y_preds, dim=1)

y_preds.item()
class_names = train_data.classes
class_names[y_preds.item()]

from torchvision import models
model_2 = models.resnet18(weights="IMAGENET1K_V1")

for param in model_2.parameters():
  param.requires_grad = False

num_ftrs  = model_2.fc.in_features
model_2.fc = nn.Linear(num_ftrs, len(train_data.classes))

model_2.to(device)

optimizer = torch.optim.Adam(model_2.fc.parameters(), lr=1e-4)
loss_fn = nn.CrossEntropyLoss()
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.1, patience=2)

import time

epochs = 10
start= time.time()
for epoch in range(10):
  train_loss, train_acc = train_model(model=model_2, loss_fn=loss_fn, optimizer=optimizer, train_loader=train_loader)
  test_loss, test_acc = test_model(model=model_2, loss_fn=loss_fn, test_loader=test_loader, scheduler=scheduler)
  print(f"Epoch: {epoch} | Train loss: {train_loss} | Train acc: {train_acc} | test loss: {test_loss} | test acc: {test_acc}")

end = time.time()
print(f"Time taken : {end-start}")

make_confusion_matrix(model=model_2, test_loader=test_loader)
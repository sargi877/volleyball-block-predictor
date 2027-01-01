import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import roc_auc_score


device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(0)

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

train_ds = datasets.ImageFolder("crops/train", tf)
val_ds = datasets.ImageFolder("crops/val", tf)
train_dl = DataLoader(train_ds, 32, True)
val_dl = DataLoader(val_ds, 32)

model = models.resnet18(weights="DEFAULT")
model.fc = nn.Linear(model.fc.in_features, 2)
model = model.to(device)
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr = 1e-4)

for epoch in range(5):
    model.train()
    train_right = 0
    for xb, yb in train_dl:
        opt.zero_grad()
        xb,yb = xb.to(device), yb.to(device)
        pred= model(xb)
        loss = loss_fn(pred,yb)
        loss.backward()
        opt.step()
        train_right += (pred.argmax(1) == yb).sum().item()

    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for xb, yb in val_dl:
            xb,yb = xb.to(device), yb.to(device)
            
            pred= model(xb)
            probs += pred.softmax(1)[:, 1].tolist()
            labels += yb.tolist()
        right = sum((p > 0.5) == (y == 1) for p, y in zip(probs, labels))
        print(epoch, "train acc", round(train_right / len(train_ds), 3), "val acc", round(right / len(labels), 3), "AUC", round(roc_auc_score(labels, probs), 3))

# training the whole cnn on 1000 pictures just memorises them,
# so here resnet only "reads" the crops and a small model learns on top
import torch
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, ConcatDataset
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import numpy as np

device = 'cuda' if torch.cuda.is_available() else 'cpu'

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
train_ds = datasets.ImageFolder("crops/train", tf)
val_ds = datasets.ImageFolder("crops/val", tf)
dl = DataLoader(ConcatDataset([train_ds, val_ds]), 64)

net = models.resnet18(weights="DEFAULT")
net.fc = torch.nn.Identity()     # no last layer, just give me the 512 numbers
net = net.to(device).eval()

xs, ys = [], []
with torch.no_grad():
    for xb, yb in dl:
        xs.append(net(xb.to(device)).cpu())
        ys.append(yb)
xs, ys = torch.cat(xs).numpy(), torch.cat(ys).numpy()

# match name is in the file name
files = train_ds.samples + val_ds.samples
match = np.array([f.replace("\\", "/").split("/")[-1].split("_rally_")[0] for f, _ in files])

aucs = []
for m in np.unique(match):
    te = match == m
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=2000))
    model.fit(xs[~te], ys[~te])
    aucs.append(roc_auc_score(ys[te], model.predict_proba(xs[te])[:, 1]))
    print(m, te.sum(), round(aucs[-1], 3))
print("mean AUC:", sum(aucs) / len(aucs))

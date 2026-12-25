"""Train the CNN and keep the version with the best validation score.

Usage: python src/train.py   (run src/prepare.py first, a GPU is much faster)
"""
from pathlib import Path

import kagglehub
import torch
from torch import nn

from knn import load_photos, report
from model import build_model
from prepare import DATASET, SEED

SIZE = (60, 80)  # width, height
EPOCHS = 15
BATCH = 64
LEARNING_RATE = 0.001
MODEL_FILE = Path("models/cnn.pt")


# Photos become (number, colors, height, width) and types become 0, 1, 2...
def to_tensors(rows, labels, types):
    width, height = SIZE
    x = torch.from_numpy(rows).reshape(-1, height, width, 3).permute(0, 3, 1, 2)
    y = torch.tensor([types.index(label) for label in labels])
    return x, y


# One epoch: see every training photo once, in groups of 64
def train_one_epoch(model, x, y, optimizer, device):
    model.train()
    loss_function = nn.CrossEntropyLoss()
    correct = 0
    for group in torch.randperm(len(x)).split(BATCH):
        photos, answers = x[group].to(device), y[group].to(device)
        scores = model(photos)                  # 1. guess
        loss = loss_function(scores, answers)   # 2. measure the error
        optimizer.zero_grad()
        loss.backward()                         # 3. find who caused it
        optimizer.step()                        # 4. correct a little
        correct += (scores.argmax(1) == answers).sum().item()
    return correct / len(x)


# Guess without learning
def predict(model, x, device):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(g.to(device)).argmax(1).cpu() for g in x.split(256)])


def main():
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Training on:", device)

    images = Path(kagglehub.dataset_download(DATASET)) / "images"
    print("Loading photos...")
    train_rows, train_labels = load_photos("train", images, SIZE)
    val_rows, val_labels = load_photos("val", images, SIZE)
    types = sorted(train_labels.unique())
    x_train, y_train = to_tensors(train_rows, train_labels, types)
    x_val, y_val = to_tensors(val_rows, val_labels, types)

    model = build_model(len(types)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    MODEL_FILE.parent.mkdir(exist_ok=True)
    best = 0
    for epoch in range(1, EPOCHS + 1):
        train_score = train_one_epoch(model, x_train, y_train, optimizer, device)
        val_score = (predict(model, x_val, device) == y_val).float().mean().item()
        print(f"Epoch {epoch:2}: train {train_score:.1%}  validation {val_score:.1%}")
        if val_score > best:
            best = val_score
            torch.save(model.state_dict(), MODEL_FILE)

    print(f"\nBest model saved in {MODEL_FILE}")
    model.load_state_dict(torch.load(MODEL_FILE))
    report(val_labels, [types[i] for i in predict(model, x_val, device)])


if __name__ == "__main__":
    main()

"""First model: compare the pixels and copy the answer of the closest photos.

Usage: python src/knn.py   (run src/prepare.py first)
"""
from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, recall_score
from sklearn.neighbors import KNeighborsClassifier

from prepare import DATASET

SIZE = (30, 40)  # width, height: smaller photos are faster to compare
NEIGHBORS = 5


# 1. Turn each photo into one long row of numbers
def load_photos(name, images, size=SIZE):
    table = pd.read_csv(f"data/{name}.csv")
    rows = []
    for product_id in table["id"]:
        photo = Image.open(images / f"{product_id}.jpg").convert("RGB").resize(size)
        rows.append(np.asarray(photo, dtype=np.float32).ravel() / 255)
    return np.stack(rows), table["articleType"]


# 2. Show the score of each type and the most common mistakes
def report(real, predicted):
    print(f"Validation accuracy: {accuracy_score(real, predicted):.1%}")

    types = sorted(real.unique())
    scores = recall_score(real, predicted, labels=types, average=None)
    print("\nPhotos found, by type:")
    print(pd.Series(scores, index=types).sort_values().map("{:.0%}".format).to_string())

    mistakes = [f"{r} -> {p}" for r, p in zip(real, predicted) if r != p]
    print("\nMost common mistakes (real -> predicted):")
    print(pd.Series(mistakes, dtype=object).value_counts().head(6).to_string())


def main():
    images = Path(kagglehub.dataset_download(DATASET)) / "images"
    print("Loading photos...")
    x_train, y_train = load_photos("train", images)
    x_val, y_val = load_photos("val", images)
    print("Train:", x_train.shape, "Validation:", x_val.shape)

    model = KNeighborsClassifier(n_neighbors=NEIGHBORS)
    model.fit(x_train, y_train)
    report(y_val, model.predict(x_val))


if __name__ == "__main__":
    main()

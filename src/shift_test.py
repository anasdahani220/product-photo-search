"""Move the validation photos to the right and see how KNN reacts.

Usage: python src/shift_test.py   (run src/prepare.py first)
"""
from pathlib import Path

import kagglehub
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from knn import NEIGHBORS, SIZE, load_photos
from prepare import DATASET

SHIFTS = [0, 1, 2, 4, 6]  # pixels, in photos that are 30 pixels wide


# Move every photo to the right and fill the empty space with white
def shift_right(rows, pixels):
    width, height = SIZE
    photos = rows.reshape(-1, height, width, 3)
    moved = np.ones_like(photos)
    moved[:, :, pixels:] = photos[:, :, :width - pixels]
    return moved.reshape(len(rows), -1)


def main():
    images = Path(kagglehub.dataset_download(DATASET)) / "images"
    print("Loading photos...")
    x_train, y_train = load_photos("train", images)
    x_val, y_val = load_photos("val", images)

    model = KNeighborsClassifier(n_neighbors=NEIGHBORS)
    model.fit(x_train, y_train)
    for pixels in SHIFTS:
        score = model.score(shift_right(x_val, pixels), y_val)
        print(f"Moved by {pixels} pixels: {score:.1%}")


if __name__ == "__main__":
    main()

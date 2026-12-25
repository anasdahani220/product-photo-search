"""Download the photos, keep 10 balanced types and split them.

Usage: python src/prepare.py
"""
from pathlib import Path

import kagglehub
import pandas as pd
from sklearn.model_selection import train_test_split

DATASET = "paramaggarwal/fashion-product-images-small"
NUMBER_OF_TYPES = 10
PHOTOS_PER_TYPE = 1000
SEED = 1  # same random choices every time


# Lesson 2: download the dataset and read the labels
def load_table():
    folder = Path(kagglehub.dataset_download(DATASET))
    table = pd.read_csv(folder / "styles.csv", on_bad_lines="skip")
    photos = {file.stem for file in (folder / "images").glob("*.jpg")}
    return table[table["id"].astype(str).isin(photos)]


# Lesson 3: keep the most common types, with the same number of photos each
def balance(table):
    types = table["articleType"].value_counts().head(NUMBER_OF_TYPES).index
    table = table[table["articleType"].isin(types)]
    return table.groupby("articleType").sample(PHOTOS_PER_TYPE, random_state=SEED)


# Lesson 4: 70% train, 15% validation, 15% test
def split(data):
    train, rest = train_test_split(
        data, test_size=0.3, stratify=data["articleType"], random_state=SEED)
    val, test = train_test_split(
        rest, test_size=0.5, stratify=rest["articleType"], random_state=SEED)
    return {"train": train, "val": val, "test": test}


def main():
    output = Path("data")
    output.mkdir(exist_ok=True)
    for name, group in split(balance(load_table())).items():
        group[["id", "articleType"]].to_csv(output / f"{name}.csv", index=False)
        print(f"{name}: {len(group)} photos")


if __name__ == "__main__":
    main()

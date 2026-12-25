"""Our first CNN. It is not trained yet.

Usage: python src/model.py   (shows how one photo changes inside the model)
"""
import torch
from torch import nn


# One block: look for patterns, keep the positive answers, make the photo smaller
def block(channels_in, filters):
    return [
        nn.Conv2d(channels_in, filters, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
    ]


def build_model(number_of_types=10):
    return nn.Sequential(
        *block(3, 16),    # 3 colors in, 16 filters
        *block(16, 32),
        *block(32, 64),
        *block(64, 128),
        nn.AdaptiveMaxPool2d(1),  # keep the biggest answer of each filter
        nn.Flatten(),
        nn.Linear(128, number_of_types),  # one score per type
    )


def main():
    model = build_model()
    x = torch.rand(1, 3, 80, 60)  # one random photo: 3 colors, 80 high, 60 wide
    print("Photo".ljust(20), tuple(x.shape))
    for layer in model:
        x = layer(x)
        print(type(layer).__name__.ljust(20), tuple(x.shape))

    numbers = sum(p.numel() for p in model.parameters())
    print(f"\nNumbers to learn: {numbers:,}")


if __name__ == "__main__":
    main()

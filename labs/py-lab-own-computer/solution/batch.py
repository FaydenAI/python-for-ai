import torch
from sklearn.datasets import load_digits
from torch import nn


def as_batch(images):
    """A stack of pictures, (pictures, height, width), as a layer for pictures reads it."""
    x = torch.tensor(images, dtype=torch.float32)
    return x.reshape(images.shape[0], 1, images.shape[1], images.shape[2])


def main():
    images = load_digits().images[:32]
    layer = nn.Conv2d(1, 4, 3)
    out = layer(as_batch(images))
    print(out.shape)


if __name__ == "__main__":
    main()

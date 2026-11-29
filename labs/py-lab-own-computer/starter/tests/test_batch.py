import numpy as np
import torch
from torch import nn

from batch import as_batch


def test_a_stack_gets_a_side_for_the_channel():
    assert as_batch(np.zeros((32, 8, 8))).shape == (32, 1, 8, 8)


def test_any_number_of_pictures_of_any_size():
    assert as_batch(np.zeros((5, 28, 28))).shape == (5, 1, 28, 28)


def test_the_numbers_stay_where_they_were():
    images = np.arange(2 * 8 * 8).reshape(2, 8, 8)
    x = as_batch(images)
    assert x.dtype == torch.float32
    assert x[1, 0, 3, 4] == images[1, 3, 4]


def test_a_layer_for_pictures_reads_it():
    out = nn.Conv2d(1, 4, 3)(as_batch(np.zeros((32, 8, 8))))
    assert out.shape == (32, 4, 6, 6)

import pytest

from config import MODEL
from model import load


@pytest.fixture(scope="session")
def loaded():
    return load(MODEL)


@pytest.fixture(scope="session")
def tokenizer(loaded):
    return loaded[0]


@pytest.fixture(scope="session")
def model(loaded):
    return loaded[1]

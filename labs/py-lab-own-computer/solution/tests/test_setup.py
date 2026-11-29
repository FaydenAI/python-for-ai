import importlib.util
import sys

import pytest


def test_python_is_new_enough():
    assert sys.version_info >= (3, 11)


@pytest.mark.parametrize("package", ["numpy", "requests", "sklearn", "torch"])
def test_package_is_installed(package):
    assert importlib.util.find_spec(package) is not None, f"{package} is missing: run uv sync"

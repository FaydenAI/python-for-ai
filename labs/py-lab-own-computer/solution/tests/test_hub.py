import json
from pathlib import Path

from hub import license_of

# The Hub's answer about GPT-2, recorded on 2026-11-26, cut to the keys the lab reads.
GPT2 = json.loads((Path(__file__).parent / "gpt2.json").read_text())


def test_the_license_is_inside_the_card_data():
    assert license_of(GPT2) == "mit"


def test_another_models_license():
    assert license_of({"id": "a-model", "cardData": {"license": "apache-2.0"}}) == "apache-2.0"

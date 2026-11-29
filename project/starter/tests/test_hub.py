import json
from pathlib import Path

from hub import claimed_accuracy, facts

# The Hub's answer about the model, saved on 2026-11-26, so these tests need no network.
CARD = json.loads((Path(__file__).parent / "model-card.json").read_text(encoding="utf-8"))


def test_facts_reads_the_task_and_the_license():
    assert facts(CARD) == {"task": "text-classification", "license": "apache-2.0", "downloads": CARD["downloads"]}


def test_claimed_accuracy_on_validation():
    assert claimed_accuracy(CARD, "validation") == 0.9105504587155964


def test_claimed_accuracy_on_train():
    assert claimed_accuracy(CARD, "train") == 0.9885521685548412


def test_claimed_accuracy_is_none_for_a_split_the_card_does_not_report():
    assert claimed_accuracy(CARD, "test") is None

import pytest
from transformers import pipeline

from model import encode, predict

TEXTS = ["I loved this film", "What a waste of a great cast.", "Not good.", "A warm, funny and clever film."]


def test_encode_pads_texts_of_different_lengths(tokenizer):
    batch = encode(tokenizer, ["I loved this film", "the cat ran away from the dog"])
    assert batch["input_ids"].shape == (2, 9)
    assert batch["attention_mask"].sum(dim=1).tolist() == [6, 9]


def test_predict_gives_a_label_and_a_chance_for_each_text(tokenizer, model):
    labels, chances = predict(tokenizer, model, TEXTS)
    assert labels == ["POSITIVE", "NEGATIVE", "NEGATIVE", "POSITIVE"]
    assert all(0.5 <= chance <= 1 for chance in chances)


def test_predict_agrees_with_the_transformers_pipeline(tokenizer, model):
    classify = pipeline("text-classification", model=model, tokenizer=tokenizer, device="cpu")
    labels, chances = predict(tokenizer, model, TEXTS)
    for label, chance, theirs in zip(labels, chances, classify(TEXTS)):
        assert label == theirs["label"]
        assert chance == pytest.approx(theirs["score"], abs=1e-5)

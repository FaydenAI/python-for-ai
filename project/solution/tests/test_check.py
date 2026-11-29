import pandas as pd
import pytest
from sklearn.metrics import accuracy_score

from check import accuracy, baseline, plot_mistakes, predict_all, surest_mistakes
from model import predict

TEXTS = ["I loved this film", "What a waste of a great cast.", "Not good.", "A warm, funny and clever film.", "the cat ran"]


@pytest.fixture
def reviews():
    return pd.DataFrame({
        "sentence": ["great", "awful", "fine", "dull", "superb"],
        "truth": ["POSITIVE", "NEGATIVE", "POSITIVE", "NEGATIVE", "POSITIVE"],
        "predicted": ["POSITIVE", "NEGATIVE", "NEGATIVE", "POSITIVE", "POSITIVE"],
        "chance": [0.99, 0.98, 0.71, 0.95, 0.97],
    })


def test_predict_all_in_batches_gives_what_one_batch_gives(tokenizer, model):
    labels, chances = predict_all(tokenizer, model, TEXTS, batch_size=2)
    one_labels, one_chances = predict(tokenizer, model, TEXTS)
    assert labels == one_labels
    assert chances == pytest.approx(one_chances, abs=1e-5)


def test_accuracy_counts_the_share_of_right_answers(reviews):
    assert accuracy(reviews) == pytest.approx(0.6)
    assert accuracy(reviews) == pytest.approx(accuracy_score(reviews["truth"], reviews["predicted"]))


def test_baseline_always_gives_the_most_common_label(reviews):
    assert baseline(reviews) == pytest.approx(0.6)
    reviews["truth"] = ["NEGATIVE"] * 4 + ["POSITIVE"]
    assert baseline(reviews) == pytest.approx(0.8)


def test_surest_mistakes_puts_the_surest_first(reviews):
    mistakes = surest_mistakes(reviews, n=5)
    assert mistakes["sentence"].tolist() == ["dull", "fine"]
    assert surest_mistakes(reviews, n=1)["sentence"].tolist() == ["dull"]


def test_plot_mistakes_saves_a_picture(reviews, tmp_path):
    path = tmp_path / "mistakes.png"
    plot_mistakes(reviews, path)
    assert path.read_bytes()[:4] == b"\x89PNG"

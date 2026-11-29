from pathlib import Path

import pandas as pd

MINE = Path(__file__).parent.parent / "my_reviews.csv"


def test_my_reviews_has_ten_sentences_and_both_labels():
    reviews = pd.read_csv(MINE)
    assert {"sentence", "label"} <= set(reviews.columns), "my_reviews.csv has a sentence column and a label column."
    assert len(reviews) >= 10, "my_reviews.csv has at least 10 reviews."
    assert set(reviews["label"]) == {0, 1}, "Each label is 0 (negative) or 1 (positive), and both are used."
    assert reviews["sentence"].str.strip().str.len().gt(0).all(), "No sentence is empty."


def test_my_reviews_fools_the_model():
    from mine import score_file

    reviews = score_file(MINE)
    fooled = reviews[(reviews["predicted"] != reviews["truth"]) & (reviews["chance"] > 0.9)]
    assert len(fooled) >= 1, "At least one review gets the wrong answer with a chance over 0.9."

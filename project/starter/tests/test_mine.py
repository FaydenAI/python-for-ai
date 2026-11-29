from pathlib import Path


def test_score_file_answers_every_review_of_a_csv():
    from mine import score_file

    reviews = score_file(Path(__file__).parent / "two_reviews.csv")
    assert len(reviews) == 2
    assert reviews["truth"].tolist() == ["POSITIVE", "NEGATIVE"]
    assert reviews["predicted"].tolist() == ["POSITIVE", "NEGATIVE"]
    assert reviews["chance"].between(0.5, 1).all()

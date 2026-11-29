import pandas as pd

from check import accuracy, answer
from config import BATCH_SIZE, MODEL
from model import load


def score_file(path):
    """The reviews of a CSV with `sentence` and `label` columns, and the model's answer for each."""
    reviews = pd.read_csv(path)
    tokenizer, model = load(MODEL)
    return answer(reviews, tokenizer, model, BATCH_SIZE)


def main():
    reviews = score_file("my_reviews.csv")
    wrong = reviews[reviews["predicted"] != reviews["truth"]]
    print(f"accuracy on {len(reviews)} reviews: {accuracy(reviews):.2f}")
    print()
    for _, row in wrong.iterrows():
        print(f"  {row['predicted']:8} {row['chance']:.3f}  {row['sentence']}")


if __name__ == "__main__":
    main()

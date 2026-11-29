import matplotlib.pyplot as plt
from datasets import load_dataset
from sklearn.dummy import DummyClassifier

from config import DATASET, SPLIT, TASK
from model import predict


def load_reviews():
    """SST-2's sentences, each with its label: 0 for negative, 1 for positive."""
    return load_dataset(DATASET, TASK, split=SPLIT).to_pandas()


def predict_all(tokenizer, model, texts, batch_size):
    labels = []
    chances = []
    for start in range(0, len(texts), batch_size):
        batch_labels, batch_chances = predict(tokenizer, model, texts[start:start + batch_size])
        labels += batch_labels
        chances += batch_chances
    return labels, chances


def answer(reviews, tokenizer, model, batch_size):
    """The reviews with the right label's name, the model's answer and its chance."""
    labels, chances = predict_all(tokenizer, model, reviews["sentence"].tolist(), batch_size)
    reviews = reviews.copy()
    reviews["truth"] = reviews["label"].map(model.config.id2label)
    reviews["predicted"] = labels
    reviews["chance"] = chances
    return reviews


def accuracy(reviews):
    return (reviews["predicted"] == reviews["truth"]).mean()


def baseline(reviews):
    """The accuracy of always giving the most common label."""
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(reviews[["sentence"]], reviews["truth"])
    guesses = dummy.predict(reviews[["sentence"]])
    return (guesses == reviews["truth"]).mean()


def surest_mistakes(reviews, n=5):
    wrong = reviews[reviews["predicted"] != reviews["truth"]]
    return wrong.sort_values("chance", ascending=False).head(n)


def plot_mistakes(reviews, path):
    wrong = reviews[reviews["predicted"] != reviews["truth"]]
    plt.hist(wrong["chance"], bins=10, range=(0.5, 1))
    plt.xlabel("the model's chance for its wrong answer")
    plt.ylabel("sentences")
    plt.savefig(path)
    plt.close()

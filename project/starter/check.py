import matplotlib.pyplot as plt
from datasets import load_dataset
from sklearn.dummy import DummyClassifier

from config import DATASET, SPLIT, TASK
from model import predict


def load_reviews():
    """SST-2's sentences, each with its label: 0 for negative, 1 for positive."""
    return load_dataset(DATASET, TASK, split=SPLIT).to_pandas()


def predict_all(tokenizer, model, texts, batch_size):
    # TODO(step 3.1): predict the texts `batch_size` at a time, and join the answers
    raise NotImplementedError("step 3.1")


def answer(reviews, tokenizer, model, batch_size):
    """The reviews with the right label's name, the model's answer and its chance."""
    labels, chances = predict_all(tokenizer, model, reviews["sentence"].tolist(), batch_size)
    reviews = reviews.copy()
    reviews["truth"] = reviews["label"].map(model.config.id2label)
    reviews["predicted"] = labels
    reviews["chance"] = chances
    return reviews


def accuracy(reviews):
    # TODO(step 3.2): the share of reviews whose predicted label is the truth
    raise NotImplementedError("step 3.2")


def baseline(reviews):
    """The accuracy of always giving the most common label."""
    # TODO(step 3.3): fit a DummyClassifier that gives the most common label, and score its guesses
    raise NotImplementedError("step 3.3")


def surest_mistakes(reviews, n=5):
    # TODO(step 3.4): the n wrong answers with the highest chance, the surest first
    raise NotImplementedError("step 3.4")


def plot_mistakes(reviews, path):
    # TODO(step 3.5): a histogram of the chance of the wrong answers, saved to `path`
    raise NotImplementedError("step 3.5")

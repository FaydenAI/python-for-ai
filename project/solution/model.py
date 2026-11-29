import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import MODEL, TRY


def load(name):
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name)
    model.eval()
    return tokenizer, model


def encode(tokenizer, texts):
    return tokenizer(texts, padding=True, truncation=True, return_tensors="pt")


def predict(tokenizer, model, texts):
    """The label the model gives each text, and its chance for that label."""
    batch = encode(tokenizer, texts)
    # Only answers here, no learning: PyTorch can skip what it keeps for training.
    with torch.no_grad():
        scores = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    rows = scores.softmax(dim=1).tolist()

    labels = []
    chances = []
    for row in rows:
        best = row.index(max(row))
        labels.append(model.config.id2label[best])
        chances.append(row[best])
    return labels, chances


def main():
    tokenizer, model = load(MODEL)
    labels, chances = predict(tokenizer, model, TRY)
    for text, label, chance in zip(TRY, labels, chances):
        print(f"{label:8} {chance:.3f}  {text}")


if __name__ == "__main__":
    main()

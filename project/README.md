# Run a pretrained model, and check its claim

You build a project that downloads a sentiment model and its test sentences from the Hugging Face Hub, checks the accuracy the model's page claims, and tries the model on reviews you wrote yourself. This is the project of *Python for AI* on [faydenai.com](https://faydenai.com/learn/python-for-ai/py-first-model).

It takes about 3 hours. You need: your own computer, with uv; Windows, Linux or a Mac with Apple silicon, since PyTorch no longer ships for Intel Macs; about 1 GB of disk for the packages, the model and the sentences.

## How to do it

Work in `starter/`, one step at a time: `starter/GUIDE.md` has the steps, and each one names the file you write and the test that tells you it works. `solution/` is the finished project: read it when you are stuck, or afterwards, to compare.

```bash
git clone https://github.com/FaydenAI/learn-python-for-ai.git
cd learn-python-for-ai/project/starter
uv sync
```

| Part | What you build |
|---|---|
| 1. Read the model's card | Before you download a model, read what its page says: what it does, its licence, and how good its makers say it is. You read it from the Hub's API, the way the course read GPT-2's entry. |
| 2. Ask the model | Now download the model, and ask it about a sentence. A model reads numbers, not words, so its tokenizer turns the words into numbers first, as the course's `encode` did. The model's answer comes back as a tensor. |
| 3. Check the claim | Now the check itself. Run the model on the 872 sentences of the validation split, count how often it is right, and set that beside the card's 0.9106. Then look at where it goes wrong, and how sure it was there. |
| 4. Your own reviews | This part is yours. Write reviews of your own, of a film, a game, a meal or anything you have an opinion on, and see how the model does on sentences that are not from its test. There is no starter code: `mine.py` and `my_reviews.csv` only say what goes in them. |

Run on Python 3.13, PyTorch 2.15.0, transformers 5.24.1, datasets 5.2.0, pandas 3.1.1, scikit-learn 1.9.1. Checked on 2026-11-26.

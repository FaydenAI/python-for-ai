# Run a pretrained model, and check its claim

A sentiment model from the Hugging Face Hub reads a sentence and says whether it is positive or negative. Its page says it is right 91.06% of the time on a public set of movie review sentences. This project downloads the model and those sentences, checks the claim, and then tries the model on reviews of your own.

This is the finished project. You build it yourself in `../starter/`, one step at a time.

## Set it up

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), on Windows, Linux or a Mac with Apple silicon: PyTorch no longer ships for Intel Macs. In this folder:

```bash
uv sync
```

It makes the project's environment in `.venv` and installs what `pyproject.toml` lists. The first run of the model downloads it, about 270 MB, and the sentences, about 3 MB. No account or key is needed.

## Run it

```bash
uv run python hub.py       # what the model's card says
uv run python model.py     # the model's answer for three sentences
uv run python main.py      # the check: the card's claim against our own run
uv run python mine.py      # the model on my_reviews.csv
uv run pytest              # the tests
```

`main.py` prints the card's claim and our accuracy side by side, the baseline, the model's surest mistakes, and saves `mistakes.png`. On a laptop's CPU it takes well under a minute.

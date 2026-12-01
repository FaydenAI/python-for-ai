# Run a pretrained model, and check its claim

A sentiment model from the Hugging Face Hub reads a sentence and says whether it is positive or negative. Its page says it is right 91.06% of the time on a public set of movie review sentences. In this project you download the model and those sentences, check the claim yourself, and then try the model on reviews of your own.

You build it here, one step at a time. `GUIDE.md` has the steps: each one names the file you write and the test that tells you it works. `../solution/` is the finished project, to read when you are stuck or to compare with at the end.

## Set it up

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), on Windows, Linux or a Mac with Apple silicon: PyTorch no longer ships for Intel Macs. In this folder:

```bash
uv sync
uv run pytest
```

`uv sync` makes the project's environment in `.venv` and installs what `pyproject.toml` lists. `uv run` runs a command in that environment, so there is nothing to activate. The tests fail at first: each step of `GUIDE.md` names the test it makes pass.

The first test that runs the model downloads it, about 270 MB. No account or key is needed.

# hub-stats, finished

The finished project of the lab *On your own computer*, in Python for AI. Read it when you are stuck, or afterwards, to compare.

`main.py` asks the Hugging Face Hub about GPT-2 and prints its downloads and its license. `batch.py` turns 32 handwritten digits into a batch that a layer for pictures can read, and prints the shape that comes out.

```bash
uv sync
uv run python main.py
uv run python batch.py
uv run pytest
```

`uv sync` makes the project's environment, `.venv`, and installs what `pyproject.toml` lists. `uv run` runs a command on that environment's Python, with no need to activate it. The Hub answers without a key, so nothing here needs an account.

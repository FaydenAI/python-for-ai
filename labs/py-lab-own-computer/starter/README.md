# hub-stats

The project of the lab *On your own computer*, in Python for AI. You build it here, one step at a time: `GUIDE.md` has the steps.

```bash
uv sync
uv run python main.py
uv run pytest
```

`uv sync` makes the project's environment, `.venv`, and installs what `pyproject.toml` lists. `uv run` runs a command on that environment's Python, with no need to activate it. Each step of the guide has its own test, and `uv run pytest` runs them all: the steps you have not built yet fail.

# Guide: On your own computer

Build it one step at a time. Each step names the file you write and the test that tells you it works. Commit when a step's test passes.

## Part 1: On your own computer

You will set Python up on your own computer, run a script that asks the Hugging Face Hub about a model, turn a stack of pictures into a batch a layer can read, and keep it all in Git with the key's file kept out.

### Step 1.1: A first run

`uv sync` made `.venv`, this project's environment, and installed what `pyproject.toml` lists, PyTorch too. `uv run` runs a command on that environment's Python, so you never activate it. Run the setup's test, then the script. It prints GPT-2's name and downloads, then stops at step 2: that line is yours to write. Then move up a folder and run it again. Python can't open the file: it looks in the terminal's folder. Move back in.

```bash
uv run pytest tests/test_setup.py
uv run python main.py
cd ..
uv run python main.py
cd hub-stats
```

Test: `uv run pytest tests/test_setup.py`

### Step 1.2: The license

Open `hub.py`. `fetch` asks the Hub about a model and gives back its JSON as a dict. Write `license_of`: it gets that dict and gives back the model's license. Like GPT-2's, it sits inside `cardData`, a dict inside the dict. The test reads the Hub's answer about GPT-2, saved in `tests/gpt2.json`, so it runs without the internet. Then run `main.py`: it prints mit.

Build: `hub.py`

Test: `uv run pytest tests/test_hub.py`

<details>
<summary>Hint</summary>

Two keys, one after the other: first `"cardData"`, then `"license"`.

</details>

### Step 1.3: A batch the layer can read

Run `uv run python batch.py`. It gives 32 digits to a layer for pictures, and it stops: the layer expected 1 channel, but got 32. Fix `as_batch` in `batch.py`, so a stack of shape (pictures, height, width) comes back as (pictures, 1, height, width), for any number of pictures of any size. Run it again and read the shape. Its last two lines run only when you run the file itself, not when the test takes `as_batch` from it.

Build: `batch.py`

Test: `uv run pytest tests/test_batch.py`

<details>
<summary>Hint</summary>

`reshape` gives the same numbers a new shape. `images.shape[0]` is how many pictures there are, and `images.shape[1]` and `images.shape[2]` are the height and the width.

</details>

### Step 1.4: Keep the key out, and commit

One day this project will need a key. Make a file named `.env` with one line, `HF_TOKEN=hf_standin`: a stand-in, not a real key. Before the first commit, open `.gitignore` and write in it the name of the file Git must never save. Then take the snapshot, and read what `git status` lists before you commit: `.env` must not be there.

```bash
git init -b main
git add .
git status
git commit -m "First version"
```

Build: `.gitignore`

Test: `uv run pytest tests/test_git.py`

<details>
<summary>Hint</summary>

One name on each line, and here one line is enough: `.env`. A line that starts with `#` is a comment, so the starter's line does nothing.

</details>

### Step 1.5: On GitHub, if you like

This step needs a GitHub account, so it is yours to skip. Make a new, empty repository on GitHub called `hub-stats`, then send your commit there with the two lines GitHub's page gives you. Open the repository on GitHub: `.gitignore`, `hub.py`, `main.py` and `batch.py` are there, and `.env` is not.

```bash
git remote add origin https://github.com/<you>/hub-stats.git
git push -u origin main
```

When this part runs: After step 3, `uv run python batch.py` prints the shape of what comes out of the layer. Which is it? The project's page checks your answer.

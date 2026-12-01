# Guide: Run a pretrained model, and check its claim

Build it one step at a time. Each step names the file you write and the test that tells you it works. Commit when a step's test passes.

## Part 1: Read the model's card

Before you download a model, read what its page says: what it does, its licence, and how good its makers say it is. You read it from the Hub's API, the way the course read GPT-2's entry.

### Step 1.1: Run the tests

Every step has a test that tells you when it works. Run them all now. They fail, and that is expected: each step below names the test it makes pass. `uv run` runs a command in the project's environment, so there is nothing to activate.

```bash
uv run pytest
```

```
FAILED tests/test_hub.py::test_facts_reads_the_task_and_the_license
FAILED tests/test_hub.py::test_claimed_accuracy_on_validation
...
15 failed in 7.59s
```

### Step 1.2: The task, the licence and the downloads

In `hub.py`, `model_info` asks the Hub about a model and gives back its JSON as a dict. `timeout=10` stops waiting after ten seconds if the Hub does not answer, and `r.raise_for_status()` stops the program when the status is not 200, so an error message is never read as data. Finish `facts`: it gives back the model's task, its licence and its downloads. The tests use a copy of the Hub's answer, `tests/model-card.json`, so they need no network. Open it, and find where each value sits.

Build: `hub.py`

Test: `uv run pytest tests/test_hub.py -k facts`

<details>
<summary>Hint</summary>

The downloads sit at the top of the dict, like the task. The licence is inside `cardData`: two keys, one after the other.

</details>

### Step 1.3: What the card claims

The card's results are in `model-index`. Each result names its dataset and the split it was measured on: `train`, the sentences the model learned from, or `validation`, sentences kept out of its learning. Each result also has a list of metrics, each a dict with a `type` and a `value`. Finish `claimed_accuracy`: find the result whose dataset is on `split`, and give back the value of its metric whose type is `"accuracy"`. When no result is on that split, give back `None`.

Build: `hub.py`

Test: `uv run pytest tests/test_hub.py -k claimed`

<details>
<summary>Hint</summary>

Two loops, one inside the other, each with an `if`. A `return` inside the loops ends the function at once, and `return None` goes after them.

</details>

### Step 1.4: Ask the Hub

Now ask the real Hub. The downloads change every day.

```bash
uv run python hub.py
```

```
distilbert/distilbert-base-uncased-finetuned-sst-2-english
{'task': 'text-classification', 'license': 'apache-2.0', 'downloads': 3145840}
accuracy on validation: 0.9105504587155964
accuracy on train: 0.9885521685548412
```

Then break it on purpose. In `config.py`, swap two letters of the model's name, and run it again. The Hub answers 401, and `raise_for_status` stops the program with that status before any key is read. Put the name back.

When this part runs: The card gives two accuracies. Which one tells you how the model does on sentences it has never seen? The project's page checks your answer.

## Part 2: Ask the model

Now download the model, and ask it about a sentence. A model reads numbers, not words, so its tokenizer turns the words into numbers first, as the course's `encode` did. The model's answer comes back as a tensor.

### Step 2.1: Texts of different lengths

In `model.py`, `load` downloads the tokenizer and the model the first time, about 270 MB, and keeps them on your computer for the next runs. A warning may ask you to set `HF_TOKEN`: this model is public, so it needs no key. For one sentence, the tokenizer gives a mark at each end and a token for each word: a batch of one text, six tokens long.

```python
batch = tokenizer(["I loved this film"], return_tensors="pt")
print(tokenizer.convert_ids_to_tokens(batch["input_ids"][0]))
print(batch["input_ids"].shape)
```

```
['[CLS]', 'i', 'loved', 'this', 'film', '[SEP]']
torch.Size([1, 6])
```

Run the test. Given two texts of different lengths, `encode` stops with an error, because a tensor is a box: every row has the same length. Read the error. It says what to add.

Build: `model.py`

Test: `uv run pytest tests/test_model.py -k encode`

<details>
<summary>Hint</summary>

The error names the argument. With it, the tokenizer fills each shorter text with padding up to the longest, and `attention_mask` marks which tokens are real.

</details>

### Step 2.2: The model's answer

Calling the model runs its `forward`, as the course's lesson on classes showed. It gives one row of scores for each text, one score for each label. `softmax` turns each row into chances that add up to 1, and `tolist` turns the tensor into Python lists. Finish `predict`: for each row, find the highest chance and its place, and turn the place into the label's name with `model.config.id2label`, a dict from 0 and 1 to `NEGATIVE` and `POSITIVE`. One test holds your answers to the transformers library's own `pipeline`, which does this whole job in one line.

Build: `model.py`

Test: `uv run pytest tests/test_model.py -k predict`

<details>
<summary>Hint</summary>

`max(row)` gives the highest chance, and `row.index(...)` gives its place in the row. Keep the label and the chance in two lists, and give both back.

</details>

### Step 2.3: Three sentences

Run `model.py` as a script. Its last two lines run `main` only when you run the file itself, and not when another file imports from it.

```bash
uv run python model.py
```

```
POSITIVE 1.000  I loved this film
NEGATIVE 1.000  What a waste of a great cast.
NEGATIVE 0.933  the cat ran
```

Add sentences of your own to `TRY` in `config.py`, and run it again.

When this part runs: What does the model answer for "the cat ran", a sentence with no feeling in it? The project's page checks your answer.

## Part 3: Check the claim

Now the check itself. Run the model on the 872 sentences of the validation split, count how often it is right, and set that beside the card's 0.9106. Then look at where it goes wrong, and how sure it was there.

### Step 3.1: In batches

In `check.py`, `load_reviews` downloads the sentences with `load_dataset`, from the datasets library, as a pandas table: a sentence a row, and its label, 0 for negative and 1 for positive. All 872 in one batch would pad every sentence to the longest, so give them to the model 32 at a time. Finish `predict_all`: take `texts` a slice at a time, call `predict` on each slice, and join the answers into one list of labels and one of chances.

Build: `check.py`

Test: `uv run pytest tests/test_check.py -k predict_all`

<details>
<summary>Hint</summary>

`range(0, len(texts), batch_size)` counts the start of each slice: 0, 32, 64 and on. `texts[start:start + batch_size]` is one slice, and `+=` adds one list's items to another.

</details>

### Step 3.2: How often it is right

`answer` puts three columns beside each sentence: `truth`, the right label's name, `predicted`, the model's, and `chance`. Finish `accuracy`: the share of rows where the two labels are the same. Compare the two columns in one line, with no loop. You get a column of True and False. The test holds your number to scikit-learn's own `accuracy_score`.

Build: `check.py`

Test: `uv run pytest tests/test_check.py -k accuracy`

<details>
<summary>Hint</summary>

True counts as 1 and False as 0, so the mean of a column of them is the share of True.

</details>

### Step 3.3: A baseline

Is 0.91 good? That depends on what a guess with no model gets. The simplest guess gives every sentence the label that comes up most. scikit-learn's `DummyClassifier(strategy="most_frequent")` is a model that learns only that. Finish `baseline`: fit it on the sentences and their `truth`, predict, and score its guesses as `accuracy` did. Give it the sentences as a table of one column, `reviews[["sentence"]]`, as scikit-learn wants a table.

Build: `check.py`

Test: `uv run pytest tests/test_check.py -k baseline`

<details>
<summary>Hint</summary>

Fit, then predict, as with the course's decision tree. It never reads the sentences: it always gives its one label.

</details>

### Step 3.4: The surest mistakes

Finish `surest_mistakes`: keep the rows where the model is wrong, sort them by `chance` from the highest, and give back the first `n`. `sort_values("chance", ascending=False)` sorts a table from the highest chance, and `head(n)` keeps its first `n` rows.

Build: `check.py`

Test: `uv run pytest tests/test_check.py -k surest`

<details>
<summary>Hint</summary>

Keep the wrong rows with a filter, `reviews["predicted"] != reviews["truth"]`, the way the course kept the heavy penguins.

</details>

### Step 3.5: How sure it was when it was wrong

Finish `plot_mistakes`: a histogram of the chance of the wrong answers only, from 0.5 to 1, in 10 bars. A script has no notebook to show a plot in, so save it to a file with `plt.savefig(path)`, then call `plt.close()` so the next plot starts clean. Name the two axes, so the picture says what it shows.

Build: `check.py`

Test: `uv run pytest tests/test_check.py -k plot`

<details>
<summary>Hint</summary>

`plt.hist(wrong["chance"], bins=10, range=(0.5, 1))`, where `wrong` holds only the wrong rows. `plt.xlabel` and `plt.ylabel` name the axes.

</details>

### Step 3.6: The check

`main.py` puts it all together. Run it.

```bash
uv run python main.py
```

```
distilbert/distilbert-base-uncased-finetuned-sst-2-english
sentences        872
card's claim     0.9106
our accuracy     0.9106
baseline         0.5092
wrong answers    78
sure and wrong   64

Its surest mistakes:
  POSITIVE 1.000  it 's somewhat clumsy and too lethargically paced -- but its story about a mysterious creature with psychic abilities offers a solid build-up , a terrific climax , and some nice chills along the way .
  POSITIVE 1.000  although huppert 's intensity and focus has a raw exhilaration about it , the piano teacher is anything but fun .
  POSITIVE 1.000  the lower your expectations , the more you 'll enjoy it .
  POSITIVE 1.000  the longer the movie goes , the worse it gets , but it 's actually pretty good in the first few minutes .
  NEGATIVE 0.999  if steven soderbergh 's ` solaris ' is a failure it is a glorious failure .

Saved mistakes.png
```

Our accuracy is the card's, to the last digit, and a guess with no model gets about half. Now open `mistakes.png`. Most wrong answers came with a chance over 0.9. A high chance is how strongly the model leans, not proof that it is right.

When this part runs: In your run of `main.py`, how many of the wrong answers had a chance over 0.9? The project's page checks your answer.

## Part 4: Your own reviews

This part is yours. Write reviews of your own, of a film, a game, a meal or anything you have an opinion on, and see how the model does on sentences that are not from its test. There is no starter code: `mine.py` and `my_reviews.csv` only say what goes in them.

### Step 4.1: Your reviews

Write ten reviews or more into `my_reviews.csv`, one a line: the sentence in double quotes, a comma, then 1 if it is positive or 0 if it is negative. Use both labels. Write them in your own words: the point is sentences the model has never met.

Build: `my_reviews.csv`

Test: `uv run pytest tests/test_my_reviews.py -k ten`

<details>
<summary>Hint</summary>

Open the file in your editor. Its first line, `sentence,label`, names the two columns: keep it.

</details>

### Step 4.2: A script for your file

Write `mine.py` in place of its three lines. It has a function, `score_file(path)`, that reads a CSV with pandas, loads the model, and gives back the table `answer` makes. And it has a `main()` that scores `my_reviews.csv` and prints the accuracy and the reviews the model got wrong, run only when the file is run as a script.

Build: `mine.py`

Test: `uv run pytest tests/test_mine.py`

<details>
<summary>Hint</summary>

`main.py` shows how the pieces fit: the imports at its top, and the two lines at its end.

</details>

### Step 4.3: Fool the model

Find a review that fools the model: one it gets wrong with a chance over 0.9. Look at what the surest mistakes of part 3 have in common, and try that: a "but" that turns the sentence around, a word like "hate" or "great" used against its meaning, a joke. Keep it in your file, with its right label.

Build: `my_reviews.csv`

Test: `uv run pytest tests/test_my_reviews.py -k fools`

<details>
<summary>Hint</summary>

Run `uv run python mine.py` after each try. It prints the reviews the model got wrong, with their chances.

</details>

### Step 4.4: Save it with Git

If your copy of the course's repository is a clone, save your work as a commit, as in the course's lesson on Git. `git status` lists `mine.py` and `my_reviews.csv`, and neither `.venv` nor `mistakes.png`: the `.gitignore` files keep those out.

```bash
uv run python mine.py
git status
git add mine.py my_reviews.csv
git commit -m "Score my own reviews"
```

When this part runs: "I expected to hate it, and I did not." is a positive review. What does the model answer? Add it to your file to find out. The project's page checks your answer.
